"""Read paired reference fields and bind them to the installed API catalog."""

import ast
import csv
from collections import defaultdict


def parameter_names(signature):
    """Return named inputs in call order, leaving variadic arguments to the notes."""
    if signature == '(...)':
        return []
    args = ast.parse('def f' + signature + ': pass').body[0].args
    names = [arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs]
    if names[:1] in (['self'], ['cls']):
        names.pop(0)
    return names


def load_details(path, signatures, reexports):
    """Reject partial translations, duplicate fields and outdated parameter names."""
    records = defaultdict(dict)
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        for row in reader:
            names = row['names'].split()
            field = row['field']
            pair = (row['zh'], row['en'])
            if not names or not field or not all(s and s.strip() for s in pair):
                raise ValueError('Incomplete API field on line {}'.format(reader.line_num))
            for name in names:
                if name not in signatures or field in records[name]:
                    raise ValueError('Unknown API or duplicate field {} {}'.format(name, field))
                records[name][field] = pair

    entries = {}
    for name, fields in records.items():
        required = parameter_names(signatures[name])
        if '@return' not in fields or set(fields) - {'@return', '@note'} != set(required):
            raise ValueError('Update fields for {} to match {}'.format(name, signatures[name]))
        entries[name] = ([(key, fields[key]) for key in required],
                         fields['@return'], fields.get('@note'))
    # A shared name is insufficient. These groups come from identity, kind and
    # signature checks in the isolated frontend used for this particular build.
    for group in reexports:
        sources = [entries[n] for n in group if n in entries]
        if sources and all(item == sources[0] for item in sources):
            for name in group:
                entries.setdefault(name, sources[0])
    return entries
