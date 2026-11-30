"""Join bounded Level Zero descriptor records to their host-chip timeline."""

from collections import Counter

from request_profile_reader import require

PREFIX = 'STRATA_PTI_MODULE '
MAX_RECORDS = 2048
FORMATS = {'0': 'spirv', '1': 'native'}


def read(text, pid, begin, end):
    modules, live, count = {}, set(), 0
    for line in text.splitlines():
        if not line.startswith(PREFIX):
            continue
        count += 1
        parts = line.removeprefix(PREFIX).split()
        require(count <= MAX_RECORDS and len(parts) >= 3 and parts[0] in ('create', 'kernel', 'destroy')
                and parts[1] == str(pid) and parts[2].isascii() and parts[2].isdecimal(),
                'invalid, foreign or overflowing module metadata')
        kind, _, number, *fields = parts
        identifier = int(number)
        if kind == 'create':
            require(identifier == len(modules) + 1 and len(fields) == 4, 'unexpected module lifetime')
            start, stop, image, size = fields
            start, stop, size = int(start), int(stop), int(size)
            require(begin <= start <= stop <= end and image in FORMATS and size > 0,
                    'invalid module format, extent or RAW interval')
            modules[identifier] = dict(start=start, stop=stop, format=FORMATS[image], size=size, kernels=[])
            live.add(identifier)
        elif kind == 'destroy':
            require(identifier in live and not fields, 'destroy without a live module')
            live.remove(identifier)
        else:
            require(identifier in live and len(fields) == 2 and fields[0] in ('0', '1'),
                    'kernel without a live module or invalid name')
            name = bytes.fromhex(fields[1]).decode('ascii')
            require(0 < len(name) <= 512 and name.isprintable()
                    and (fields[0] == '1') == (len(name) == 512), 'invalid bounded kernel name')
            modules[identifier]['kernels'].append(dict(name=name, truncated=fields[0]=='1'))
    require(modules and any(m['kernels'] for m in modules.values()), 'missing module and kernel metadata')
    return list(modules.values())


def match(modules, spans):
    timings = sorted((m['start'], m['stop']) for m in modules)
    require(len(timings) == len(spans) and all(abs(a - c) <= 2 and abs(b - d) <= 2
            for (a, b), (c, d) in zip(timings, sorted(spans), strict=True)),
            'module descriptor intervals differ from the host timeline')


def summarize(modules):
    return dict(modules=len(modules), calls_by_format=dict(Counter(m['format'] for m in modules)),
                kernels=sum(len(m['kernels']) for m in modules), unnamed=sum(not m['kernels'] for m in modules))
