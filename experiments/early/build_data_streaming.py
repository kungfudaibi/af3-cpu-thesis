"""Generate the complete CCD with bounded parsing overhead; no entries removed.

Uses the same AF3 C++ parser, tuple conversion and pickle format as build_data.
Unlike the original converter, never holds the full CIF and full parsed C++ map
alongside the complete Python result. Repeated strings share storage only.
"""
from importlib import resources
import itertools
import pickle
import sys
from alphafold3.cpp import cif_dict
from alphafold3.constants.converters import chemical_component_sets_gen
import alphafold3.constants.converters
import share.libcifpp


def blocks(path):
    chunk = []
    in_text = False
    with path.open('rb') as source:
        for line in source:
            if not in_text and line.startswith(b'data_') and chunk:
                yield b''.join(chunk)
                chunk = []
            chunk.append(line)
            if line.startswith(b';'):
                in_text = not in_text
    if chunk:
        yield b''.join(chunk)


def parse(block):
    return {key: {sys.intern(k): tuple(sys.intern(v) for v in values)
                  for k, values in component.items()}
            for key, component in cif_dict.parse_multi_data_cif(block).items()}


def main():
    source = resources.files(share.libcifpp).joinpath('components.cif')
    out = resources.files(alphafold3.constants.converters)
    first = list(itertools.islice(blocks(source), 5))
    streamed = {}
    for block in first:
        streamed.update(parse(block))
    reference = {key: {k: tuple(v) for k, v in value.items()}
                 for key, value in cif_dict.parse_multi_data_cif(b''.join(first)).items()}
    assert streamed == reference, 'Streaming parser equivalence check failed'
    print('First five blocks match original full-block converter exactly.', flush=True)
    result = {}
    expected = 0
    for number, block in enumerate(blocks(source), 1):
        parsed = parse(block)
        assert not result.keys() & parsed.keys(), 'Duplicate CCD ID'
        expected += len(parsed)
        result.update(parsed)
        if number % 5000 == 0:
            print(f'Parsed {len(result)} CCD entries', flush=True)
    assert len(result) == expected
    target = out.joinpath('ccd.pickle')
    temporary = out.joinpath('ccd.pickle.streaming.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(target)
    print(f'Saved all {len(result)} CCD entries.', flush=True)
    sets = chemical_component_sets_gen.find_ions_and_glycans_in_ccd(result)
    with out.joinpath('chemical_component_sets.pickle').open('wb') as handle:
        pickle.dump(sets, handle)
    print('Complete CCD preparation succeeded.', flush=True)


if __name__ == '__main__':
    main()
