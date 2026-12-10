"""Replay source records and release gates without overwriting bundle-1 evidence."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import platform
import subprocess
import sys
from pathlib import Path

import resolve_issue36_film_input_release as release
import resolve_issue42_film_transport as transport

ROOT = release.ROOT
RUN = release.ANALYSIS / 'results/runs/issue78_bundle3'
CORRECTION = RUN.with_name('issue78_bundle3_correction')
SCRATCH = ROOT / '.pse-runs/nccc_validation/issue78_bundle3'
ARCHIVE = 'archive/nccc_validation/issue127-pre-cleanup'


def check_retained() -> None:
    def rows(path):
        with path.open(newline='') as stream:
            return list(csv.DictReader(stream))

    comparison = json.loads((RUN / 'comparison.json').read_text())
    transport_dir = RUN / 'transport'
    transport_summary = json.loads((transport_dir / 'summary.json').read_text())
    transport_states = rows(transport_dir / 'transport_comparison.csv')
    transport_counts = {
        'transport_records': len(rows(transport_dir / 'transport_inputs.csv')),
        'declared_comparison_states': len(transport_states),
        'evaluated_comparison_states': sum(row['attempt_status'] != 'not_attempted' for row in transport_states),
        'scientifically_admitted_states': sum(row['decision'] == 'admitted' for row in transport_states),
    }
    release.require(
        transport_counts == transport_summary['row_counts'] == comparison['transport']['after']
        == dict(transport_records=13, declared_comparison_states=5, evaluated_comparison_states=0,
                scientifically_admitted_states=0),
        'Bundle-3 transport counts changed',
    )
    for key, filename in [('transport_comparison', 'transport_comparison.csv'), ('report', 'transport.md')]:
        release.require(
            sha256((transport_dir / filename).read_bytes()).hexdigest() == transport_summary['output_sha256'][key],
            f'Bundle-3 transport receipt disagrees with {filename}',
        )

    release_dir = CORRECTION / 'release'
    corrected = json.loads((release_dir / 'summary.json').read_text())
    release_states = rows(release_dir / 'release_states.csv')
    release.require(
        {row['state_id'] for row in release_states} == {row['state_id'] for row in transport_states}
        and len(release_states) == 5
        and all(row['release_status'] == 'blocked' and row['admission_decision'] == 'not_admitted'
                for row in release_states)
        and corrected['row_counts'] == comparison['release']['after']
        == dict(declared_states=5, blocked_states=5, admitted_states=0, release_files_created=0)
        and corrected['release_guard']['partial_release_absent']
        and corrected['downstream_issue30'] == 'blocked'
        and corrected['uncertainty_propagation_attempted'] is False,
        'Bundle-3 corrected release no longer records five blocked states and zero releases',
    )
    archive = comparison['parameter_archive_verification']
    bundle = corrected['bundle']
    release.require(
        archive['status'] == 'verified'
        and archive['outer_sha256'] == bundle['outer_sha256']
        and archive['acquisition'] == bundle['acquisition']
        and archive['member_count'] == len(bundle['manifest_members'])
        and bundle['outer_and_member_hashes_verified']
        and bundle['extracted_wheel_member_verified'],
        'Bundle-3 archive verification receipt disagrees with corrected release',
    )

    admission = json.loads((release_dir / 'property_admission.json').read_text())
    expected = {('density', 'loaded'): (68, 0), ('dynamic_viscosity', 'loaded'): (75, 0),
                ('density', 'unloaded'): (35, 35), ('dynamic_viscosity', 'unloaded'): (35, 35)}
    release.require(admission == comparison['property_admission']
                    and len(admission['comparison']) == len(expected), 'Bundle-3 property receipt changed')
    for row in admission['comparison']:
        key = row['property'], row['loading_state']
        release.require(
            (row['source_rows'], row['bundle3_admitted_rows']) == expected.pop(key, None)
            and (row['bundle3_row_uncertainty'] is None) == (row['loading_state'] == 'loaded'),
            f'Bundle-3 row uncertainty or admission changed for {key}',
        )
    uncertainty = json.loads((CORRECTION / 'loaded_density_uncertainty_check.json').read_text())
    unchanged = json.loads((CORRECTION / 'retained_bytes_check.json').read_text())
    prior = comparison['unchanged_result_files']
    release.require(
        uncertainty['loaded_density_combined_relative_uncertainty_percent'] is None
        and uncertainty['loaded_density_combined_uncertainty_kg_m3'] is None
        and uncertainty['density_observations_and_interpolation_unchanged_against_main']
        and unchanged['byte_unchanged']
        and unchanged['pre_existing_result_files_checked'] == prior['count']
        and unchanged['baseline_commit'] == prior['comparison_base_commit'],
        'Bundle-3 uncertainty or historical byte receipt changed',
    )
    print('Bundle 3 retained receipts: 5 declared, 5 blocked, 0 admitted, 0 release files. '
          'Loaded density/viscosity: 68/75 excluded. Unloaded: 35/35 admitted.')



def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def replay(stage: str, run: Path) -> None:
    revision, dirty = release.git_revision()
    metadata = {
        'source_revision': revision,
        'generator_sha256': release.sha256_path(Path(__file__)),
        'exact_command': f'uv run --frozen python {Path(__file__).relative_to(ROOT)} --stage {stage} --output-dir {run.relative_to(ROOT)}',
        'machine': platform.platform(), 'workers': 1,
        'run_id': f'issue78_bundle3_{stage}_{revision[:12]}',
    }
    output = run / stage
    output.mkdir(parents=True, exist_ok=True)
    if stage == 'transport':
        config = transport.load_json(transport.INPUT)
        metadata['input_sha256'] = transport.sha256(transport.INPUT)
        documents = transport.validate_source_documents(config)
        i35, i40, i41, dependencies = transport.validate_dependencies(config)
        replay35 = transport.replay_issue35(config)
        rows = transport.source_rows(config, metadata)
        comparison = transport.comparison_rows(config, dependencies['issue40_rows'], metadata)
        transport.write_csv(output / 'transport_inputs.csv', rows, transport.SOURCE_FIELDS)
        transport.write_csv(output / 'transport_comparison.csv', comparison, transport.COMPARISON_FIELDS)
        report = output / 'transport.md'
        report.write_text('Bundle 3 source correction: loaded density and viscosity are not admitted; no loaded row-level uncertainty. All five transport states remain blocked; no flux or uncertainty interval is calculated. Amundsen2009 pp. 3096-3100.\n')
        summary = {
            'metadata': metadata, 'input': config,
            'row_counts': {
                'transport_records': len(rows), 'declared_comparison_states': len(comparison),
                'evaluated_comparison_states': sum(r['attempt_status'] != 'not_attempted' for r in comparison),
                'scientifically_admitted_states': sum(r['decision'] == 'admitted' for r in comparison),
            },
            'source_documents_verified': documents, 'issue35_replay': replay35,
            'gates': {'physical_transport_adoption': False, 'no_package_or_parameter_identity_used': True, 'no_capture_inference': True},
            'output_sha256': {'transport_comparison': transport.sha256(output / 'transport_comparison.csv'), 'report': transport.sha256(report)},
        }
    else:
        config = release.load_json(release.INPUT)
        metadata['input_sha256'] = release.sha256_path(release.INPUT)
        owner = release.validate_work_package_a(config)
        guard = release.validate_release_guard(config)
        archive_relative_path = 'analyses/mea_parameter_bundle/results/handoff/mea-reactive-epcsaft-parameter-bundle.zip'
        archive_revision = release.git_output(Path(owner['local_checkout']), 'rev-parse', '97e9c15')
        scratch = ROOT / '.tmp_local/issue78_parameter_archive'
        scratch.mkdir(parents=True, exist_ok=True)
        archive_path = scratch / 'mea-reactive-epcsaft-parameter-bundle.zip'
        with archive_path.open('wb') as archive:
            subprocess.run(['git', '-C', owner['local_checkout'], 'show',
                f'{archive_revision}:{archive_relative_path}'], stdout=archive, check=True)
        bundle = release.validate_bundle({**config, 'bundle': {**config['bundle'], 'path': str(archive_path)}})
        bundle['acquisition'] = {
            'repository': owner['repository'], 'revision': archive_revision,
            'path': archive_relative_path,
            'blob': release.git_output(Path(owner['local_checkout']), 'rev-parse', f'{archive_revision}:{archive_relative_path}'),
            'method': 'git show into ignored scratch; existing validate_bundle checks outer and member hashes',
        }
        input_bytes = subprocess.check_output(['git', '-C', owner['local_checkout'], 'show',
            f"{owner['owner_revision']}:{owner['files'][0]['path']}"])
        properties = json.loads(input_bytes)['property_inputs']
        observation = properties[0]
        observation_bytes = subprocess.check_output(['git', '-C', owner['local_checkout'], 'show',
            f"{owner['owner_revision']}:{observation['data_path']}"])
        release.require(release.sha256_bytes(observation_bytes) == observation['data_sha256'],
                        'Bundle-3 property observation hash changed')
        observations = list(csv.DictReader(io.StringIO(observation_bytes.decode())))
        correction = []
        for prop in properties:
            name = 'density' if 'density' in prop['input_id'] else 'dynamic_viscosity'
            loaded = prop['loading_state'] == 'loaded'
            selected = [row for row in observations if row['property'] == name
                        and (float(row['co2_loading_mol_per_mol_mea'] or 0) > 0) == loaded]
            release.require(bool(selected), f'No source rows found for {name}')
            release.require(not loaded or prop['applicable_uncertainty'] is None,
                            'Loaded row-level uncertainty was admitted')
            correction.append({'property': name, 'loading_state': prop['loading_state'],
                'source_rows': len(selected), 'bundle1_admitted_rows': len(selected),
                'bundle3_admitted_rows': 0 if loaded else len(selected),
                'bundle3_row_uncertainty': prop['applicable_uncertainty'],
                'bundle3_admission_status': prop['admission_status']})
        save(output / 'property_admission.json', {'observation_path': observation['data_path'],
            'observation_sha256': observation['data_sha256'], 'comparison': correction})
        dependencies = release.validate_dependency_files(config)
        rows = release.build_rows(config, dependencies, metadata)
        transport.write_csv(output / 'release_states.csv', rows, release.RESULT_FIELDS)
        summary = {
            'metadata': metadata, 'input': config, 'work_package_a': owner,
            'release_guard': guard, 'bundle': bundle,
            'row_counts': {'declared_states': len(rows), 'blocked_states': sum(r['admission_decision'] != 'admitted' for r in rows), 'admitted_states': sum(r['admission_decision'] == 'admitted' for r in rows), 'release_files_created': 0},
            'uncertainty_propagation_attempted': False,
            'downstream_issue30': 'blocked',
        }
        # Exercise rejection as well as the normal absent-file guard. The
        # temporary sentinel is confined to this run, never a release path.
        sentinel = output / 'release_guard_sentinel.json'
        sentinel.write_text('{}\n')
        try:
            guarded = {**config, 'release_guard': {**config['release_guard'], 'external_paths': [str(sentinel)]}}
            try:
                release.validate_release_guard(guarded)
            except ValueError as error:
                summary['release_guard_existing_file_rejected'] = str(error)
            else:
                raise AssertionError('release guard accepted an existing release file')
        finally:
            sentinel.unlink()
    summary['source_worktree_dirty'] = dirty
    save(output / 'summary.json', summary)
    print(json.dumps(summary['row_counts'], indent=2))
    if stage == 'release':
        print(json.dumps({'archive_sha256': bundle['outer_sha256'],
            'member_count': len(bundle['manifest_members']),
            'outer_and_member_hashes_verified': bundle['outer_and_member_hashes_verified'],
            'extracted_wheel_member_verified': bundle['extracted_wheel_member_verified'],
            'acquisition': bundle['acquisition']}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-retained', action='store_true')
    mode.add_argument('--stage', choices=['transport', 'release'])
    parser.add_argument('--output-dir', type=Path, default=SCRATCH)
    parser.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_retained:
        check_retained()
        return 0
    if not (release.ANALYSIS / 'results/final').is_dir():
        parser.error(f'Source replay requires a checkout of {ARCHIVE}')
    if args.execute:
        replay(args.stage, args.output_dir.resolve())
    else:
        execution = {'wall_limit_s': 120}
        directory = args.output_dir / args.stage
        directory.mkdir(parents=True, exist_ok=True)
        save(directory / 'execution.json', {'execution': execution})
        with (directory / 'run.log').open('w') as log:
            subprocess.run([sys.executable, str(Path(__file__)), '--stage', args.stage, '--output-dir', str(args.output_dir), '--execute'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=execution['wall_limit_s'], check=True)
        print((directory / 'run.log').read_text())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
