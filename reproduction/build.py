import csv
import io
import json
import pathlib

import numpy as np
import pandas as pd

from source_io import fetch

SOURCE_URL = 'https://raw.githubusercontent.com/data-liberation-project/aphis-inspection-reports/main/data/combined/inspections.csv'
TARGET = 'any_nci'
ID_COL = 'facility_id'
TIME_COL = 'web_inspectionDate'
FEATURES = ['prior_any_nci', 'prior_direct_count', 'prior_critical_count', 'prior_noncritical_count', 'prior_teachable_count', 'days_since_prior', 'prior_animals_total', 'prior_inspection_count', 'license_type', 'customer_state', 'current_year', 'current_quarter']
OUTPUT_COLUMNS = [ID_COL, TIME_COL, TARGET] + FEATURES
TRAIN_START = pd.Timestamp('2018-01-01')
TRAIN_END = pd.Timestamp('2021-01-01')
EVAL_END = pd.Timestamp('2023-01-01')
HOLDOUT_END = pd.Timestamp('2025-01-01')
SPLIT_WINDOWS = {'train': (TRAIN_START, TRAIN_END), 'eval': (TRAIN_END, EVAL_END), 'holdout': (EVAL_END, HOLDOUT_END)}
SEED = 20241204
CHUNK = 500000
BASE_FIELDS = ['web_customerNumber', 'pdf_site_id', 'web_inspectionDate', 'pdf_insp_type', 'web_direct', 'web_critical', 'web_nonCritical', 'web_teachableMoments', 'pdf_animals_total', 'licenseType', 'customer_state']
OPTIONAL_ORDER_FIELDS = ['hash_id', 'pdf_insp_id']
COUNT_FIELDS = ['web_direct', 'web_critical', 'web_nonCritical', 'web_teachableMoments', 'pdf_animals_total']
DOCUMENTED_CLASSES = frozenset(['A', 'B', 'C', 'R', 'H', 'T'])
LABEL_FIELDS = ['web_direct', 'web_critical', 'web_nonCritical']
PRIOR_FEATURES = ['prior_direct_count', 'prior_critical_count', 'prior_noncritical_count', 'prior_teachable_count', 'prior_animals_total', 'prior_any_nci_prior', '_p_date']


def _clean(series):
    return series.astype('string').str.strip()


def _numeric(series):
    text = series.astype('string').str.strip().str.replace(',', '', regex=False)
    return pd.to_numeric(text, errors='coerce')


def _tail_width(path, window=256000):
    size = path.stat().st_size
    with open(path, 'rb') as handle:
        handle.seek(max(0, size - window))
        tail = handle.read().decode('utf-8', 'replace')
    rows = [row for row in csv.reader(io.StringIO(tail)) if row]
    if not rows:
        return 0
    return len(rows[-1])


def _fail(checks, headers, member):
    failed = [item for item in checks if not item['passed']]
    if failed:
        message = ('Source checks failed: ' + json.dumps(failed, default=str)
                   + '. Observed headers: ' + json.dumps(headers)
                   + '. Selected source member: ' + str(member))
        raise AssertionError(message[:4000])


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    src = pathlib.Path(fetch(SOURCE_URL, cache, 'aphis_inspections.csv'))
    header = pd.read_csv(src, nrows=0, encoding='utf-8-sig')
    headers = [str(name) for name in header.columns]
    missing = [name for name in BASE_FIELDS if name not in headers]
    if missing:
        raise AssertionError(('Required source fields are missing: ' + json.dumps(missing)
                              + '. Observed headers: ' + json.dumps(headers)
                              + '. Selected source member: ' + src.name)[:4000])
    usecols = [name for name in BASE_FIELDS + OPTIONAL_ORDER_FIELDS if name in headers]
    file_size = src.stat().st_size
    tail_width = _tail_width(src)
    if tail_width != len(headers):
        raise AssertionError(('Downloaded file tail does not match the header width: final record has '
                              + str(tail_width) + ' fields, header has ' + str(len(headers))
                              + ' fields; file ' + src.name + ' is ' + str(file_size)
                              + ' bytes; url ' + SOURCE_URL)[:4000])

    frames = []
    total_rows = 0
    routine_rows = 0
    non_routine_rows = 0
    unparseable_date_rows = 0
    missing_key_rows = 0
    documented_seen = set()

    for chunk in pd.read_csv(src, dtype=str, chunksize=CHUNK, encoding='utf-8-sig', usecols=usecols, keep_default_na=True):
        n = len(chunk)
        if n == 0:
            continue
        chunk['_row_order'] = np.arange(total_rows, total_rows + n, dtype=np.int64)
        total_rows += n
        kind = _clean(chunk['pdf_insp_type']).str.upper()
        mask = kind.eq('ROUTINE INSPECTION').fillna(False).to_numpy(dtype=bool)
        kept = int(mask.sum())
        non_routine_rows += int(n - kept)
        if kept == 0:
            continue
        routine_rows += kept
        sub = chunk.loc[mask].copy()
        raw_dates = _clean(sub['web_inspectionDate'])
        parsed = pd.to_datetime(raw_dates, format='%Y-%m-%d', errors='coerce')
        leftover = parsed.isna() & raw_dates.notna()
        if bool(leftover.any()):
            try:
                parsed.loc[leftover] = pd.to_datetime(raw_dates.loc[leftover], errors='coerce')
            except (ValueError, TypeError):
                pass
        good = parsed.notna()
        unparseable_date_rows += int((~good).sum())
        if not bool(good.any()):
            continue
        sub = sub.loc[good].copy()
        sub[TIME_COL] = parsed.loc[good].dt.normalize()
        for col in COUNT_FIELDS:
            sub[col] = _numeric(sub[col])
        customer = _clean(sub['web_customerNumber'])
        site = _clean(sub['pdf_site_id']).fillna('')
        customer_ok = (customer.notna() & customer.ne('')).fillna(False)
        site_ok = site.ne('').fillna(False)
        fid = pd.Series(pd.NA, index=sub.index, dtype='object')
        if bool(customer_ok.any()):
            fid.loc[customer_ok] = customer.loc[customer_ok].astype(str)
        combo = customer_ok & site_ok
        if bool(combo.any()):
            fid.loc[combo] = customer.loc[combo].astype(str) + '|' + site.loc[combo].astype(str)
        fid_str = fid.astype('string').str.strip()
        key_missing = (fid_str.isna() | fid_str.eq('')).fillna(True)
        missing_key_rows += int(key_missing.sum())
        sub[ID_COL] = fid_str
        sub = sub.loc[(~key_missing).to_numpy(dtype=bool)].copy()
        if sub.empty:
            continue
        license_values = _clean(sub['licenseType']).str.upper().dropna().unique().tolist()
        documented_seen.update(value for value in license_values if value in DOCUMENTED_CLASSES)
        frames.append(sub[[ID_COL, TIME_COL, '_row_order'] + COUNT_FIELDS + ['licenseType', 'customer_state']])

    if not frames:
        raise AssertionError(('No routine inspection rows with a parseable inspection date and a facility key. Observed headers: '
                              + json.dumps(headers) + '. Selected source member: ' + src.name)[:4000])
    routine = pd.concat(frames, ignore_index=True).reset_index(drop=True)

    direct = routine['web_direct'].to_numpy(dtype=float)
    critical = routine['web_critical'].to_numpy(dtype=float)
    noncritical = routine['web_nonCritical'].to_numpy(dtype=float)
    known = ~(np.isnan(direct) | np.isnan(critical) | np.isnan(noncritical))
    positive = (direct > 0) | (critical > 0) | (noncritical > 0)
    zero = (direct == 0) & (critical == 0) & (noncritical == 0)
    label_array = np.full(len(routine), -1, dtype=np.int8)
    label_array[known & positive] = 1
    label_array[known & zero] = 0
    labels = pd.Series(label_array, dtype='Int64').mask(pd.Series(label_array < 0))
    routine[TARGET] = labels
    routine['prior_any_nci'] = labels

    routine = routine.sort_values([ID_COL, TIME_COL, '_row_order'], kind='mergesort').reset_index(drop=True)
    seq = routine.groupby(ID_COL, sort=False, dropna=False).cumcount().to_numpy(dtype=np.int64)
    same_date = routine.groupby([ID_COL, TIME_COL], sort=False, dropna=False).cumcount().to_numpy(dtype=np.int64)
    prior_counts = seq - same_date
    routine['prior_inspection_count'] = pd.array(prior_counts, dtype='Int64')

    prior_cols = [ID_COL, TIME_COL] + LABEL_FIELDS + ['web_teachableMoments', 'pdf_animals_total', 'prior_any_nci']
    prior_tbl = routine[prior_cols].drop_duplicates(subset=[ID_COL, TIME_COL], keep='last')
    prior_tbl = prior_tbl.sort_values([ID_COL, TIME_COL], kind='mergesort').reset_index(drop=True)
    grp = prior_tbl.groupby(ID_COL, sort=False, dropna=False)
    shifted = {
        '_p_date': grp[TIME_COL].shift(1),
        'prior_direct_count': grp['web_direct'].shift(1),
        'prior_critical_count': grp['web_critical'].shift(1),
        'prior_noncritical_count': grp['web_nonCritical'].shift(1),
        'prior_teachable_count': grp['web_teachableMoments'].shift(1),
        'prior_animals_total': grp['pdf_animals_total'].shift(1),
        'prior_any_nci_prior': grp['prior_any_nci'].shift(1),
    }
    for name, values in shifted.items():
        prior_tbl[name] = values

    in_window = (routine[TIME_COL].ge(TRAIN_START) & routine[TIME_COL].lt(HOLDOUT_END)).to_numpy(dtype=bool)
    has_prior = prior_counts > 0
    has_label = routine[TARGET].notna().to_numpy(dtype=bool)
    excluded_unknown = int(np.count_nonzero(in_window & has_prior & ~has_label))
    eligible_mask = in_window & has_prior & has_label
    eligible = routine.loc[eligible_mask].copy()
    if eligible.empty:
        raise AssertionError(('No eligible selected inspections. Observed headers: ' + json.dumps(headers)
                              + '. Selected source member: ' + src.name)[:4000])
    rng = np.random.default_rng(SEED)
    eligible['_pick'] = rng.random(len(eligible))
    eligible = eligible.sort_values([ID_COL, '_pick', TIME_COL, '_row_order'], kind='mergesort')
    selected = eligible.drop_duplicates(subset=[ID_COL], keep='first').copy()

    merged = selected.merge(prior_tbl[[ID_COL, TIME_COL] + PRIOR_FEATURES], on=[ID_COL, TIME_COL], how='left', sort=False, validate='one_to_one')
    missing_prior = int(merged['_p_date'].isna().sum())
    if missing_prior:
        raise AssertionError(('Selected rows lack a strictly earlier routine inspection record: ' + str(missing_prior)
                              + '. Join fields used: ' + json.dumps([ID_COL, TIME_COL])
                              + '. Observed headers: ' + json.dumps(headers)
                              + '. Selected source member: ' + src.name)[:4000])
    merged['days_since_prior'] = (merged[TIME_COL] - merged['_p_date']).dt.days
    merged['current_year'] = merged[TIME_COL].dt.year
    merged['current_quarter'] = merged[TIME_COL].dt.quarter
    merged['license_type'] = _clean(merged['licenseType'])
    merged['customer_state'] = _clean(merged['customer_state'])

    out = pd.DataFrame({
        ID_COL: merged[ID_COL].astype('string'),
        TIME_COL: merged[TIME_COL],
        TARGET: merged[TARGET].astype('Int64'),
        'prior_any_nci': merged['prior_any_nci_prior'].astype('Int64'),
        'prior_direct_count': merged['prior_direct_count'].astype('Int64'),
        'prior_critical_count': merged['prior_critical_count'].astype('Int64'),
        'prior_noncritical_count': merged['prior_noncritical_count'].astype('Int64'),
        'prior_teachable_count': merged['prior_teachable_count'].astype('Int64'),
        'days_since_prior': merged['days_since_prior'].astype('Int64'),
        'prior_animals_total': merged['prior_animals_total'].astype('Int64'),
        'prior_inspection_count': merged['prior_inspection_count'].astype('Int64'),
        'license_type': merged['license_type'],
        'customer_state': merged['customer_state'],
        'current_year': merged['current_year'].astype('Int64'),
        'current_quarter': merged['current_quarter'].astype('Int64'),
    })
    split_col = pd.Series(pd.NA, index=out.index, dtype='object')
    split_col.loc[out[TIME_COL].ge(TRAIN_START) & out[TIME_COL].lt(TRAIN_END)] = 'train'
    split_col.loc[out[TIME_COL].ge(TRAIN_END) & out[TIME_COL].lt(EVAL_END)] = 'eval'
    split_col.loc[out[TIME_COL].ge(EVAL_END) & out[TIME_COL].lt(HOLDOUT_END)] = 'holdout'
    out['_split'] = split_col
    unmapped = int(out['_split'].isna().sum())
    if unmapped:
        raise AssertionError(('Selected inspections fall outside the fixed split windows: ' + str(unmapped)
                              + '. Observed headers: ' + json.dumps(headers)
                              + '. Selected source member: ' + src.name)[:4000])

    parts = {}
    for split in ['train', 'eval', 'holdout']:
        part = out.loc[out['_split'].eq(split), OUTPUT_COLUMNS]
        part = part.sort_values([TIME_COL, ID_COL], kind='mergesort').reset_index(drop=True).copy()
        parts[split] = part

    coverage = {name: int(out[name].notna().sum()) for name in FEATURES}
    count_records = []
    unit_failures = []
    for name in ['prior_direct_count', 'prior_critical_count', 'prior_noncritical_count', 'prior_teachable_count', 'prior_animals_total']:
        values = merged[name].to_numpy(dtype=float)
        values = values[~np.isnan(values)]
        invalid = int(np.count_nonzero((values < 0) | (np.mod(values, 1.0) != 0)))
        count_records.append({'column': name, 'non_null': int(values.size), 'min': None if values.size == 0 else float(values.min()), 'max': None if values.size == 0 else float(values.max()), 'invalid': invalid})
        if invalid:
            unit_failures.append(name)
    day_values = merged['days_since_prior'].to_numpy(dtype=float)
    day_values = day_values[~np.isnan(day_values)]
    bad_days = int(np.count_nonzero((day_values <= 0) | (np.mod(day_values, 1.0) != 0)))
    day_record = {'column': 'days_since_prior', 'non_null': int(day_values.size), 'min': None if day_values.size == 0 else float(day_values.min()), 'max': None if day_values.size == 0 else float(day_values.max()), 'invalid': bad_days}

    checks = []

    def add(check, observed, expected, passed, kind=None):
        item = {'check': check, 'observed': observed, 'expected': expected, 'passed': bool(passed)}
        if kind is not None:
            item['kind'] = kind
        checks.append(item)

    add('required source fields present', json.dumps(headers), 'all publisher fields used by the frozen task are present in the live header', not missing)
    add('downloaded file final record width', str(tail_width), 'equals header width ' + str(len(headers)) + ' so the local copy is not truncated', tail_width == len(headers))
    add('source rows read', str(total_rows), 'a nonempty publisher CSV', total_rows > 0)
    add('pdf inspection type tallies', json.dumps({'routine_rows': routine_rows, 'non_routine_rows': non_routine_rows}), 'routine rows retained; other inspection types recorded without aborting', routine_rows > 0)
    add('routine inspection date parsing', str(unparseable_date_rows), 'only routine rows with a parseable inspection date are used', unparseable_date_rows >= 0 and bool(merged[TIME_COL].notna().all()))
    add('facility key completeness', str(missing_key_rows), 'routine rows without a customer number and site id are dropped and counted', bool(merged[ID_COL].notna().all()))
    add('documented licence class coverage', json.dumps(sorted(documented_seen)), 'at least one documented APHIS certificate class from A, B, C, R, H, T appears in routine inspections', len(documented_seen) > 0)
    add('indeterminate current outcomes excluded', str(excluded_unknown), 'rows with unknown current counts are dropped and never labelled zero', excluded_unknown >= 0)
    add('selected rows have a strictly earlier routine record', str(missing_prior), 'zero unmatched prior records after the facility and date join', missing_prior == 0)
    add('prior report count units', json.dumps(count_records), 'prior NCI and animal counts are nonnegative whole numbers', not unit_failures, kind='unit')
    add('days since prior inspection units', json.dumps(day_record), 'calendar days between inspections are strictly positive whole days', bad_days == 0, kind='unit')
    add('target is binary zero or one', str(sorted(out[TARGET].dropna().unique().tolist())), 'exactly 0 and 1 with no missing values', bool(out[TARGET].notna().all() and out[TARGET].isin([0, 1]).all()))
    add('facility identifiers unique', str(int(out[ID_COL].duplicated().sum())), 'zero duplicate facility identifiers', int(out[ID_COL].duplicated().sum()) == 0)
    add('shipped columns exact', json.dumps(list(OUTPUT_COLUMNS)), 'declared identifier, time, target and feature names in every split', all(list(parts[split].columns) == OUTPUT_COLUMNS for split in parts))
    add('feature non-null coverage', json.dumps(coverage), 'each declared feature has at least one observed value; blanks are not zero-filled', all(value > 0 for value in coverage.values()))
    add('scored label fields are not shipped as features', json.dumps([name for name in LABEL_FIELDS if name in FEATURES]), 'no current-inspection NCI count appears in the feature list', not any(name in FEATURES for name in LABEL_FIELDS))
    split_ids = {split: set(parts[split][ID_COL].tolist()) for split in parts}
    overlaps = {}
    for left in ['train', 'eval', 'holdout']:
        for right in ['train', 'eval', 'holdout']:
            if left < right:
                overlap = split_ids[left] & split_ids[right]
                if overlap:
                    overlaps[left + '_' + right] = len(overlap)
    add('splits share no facility', json.dumps(overlaps), 'no facility identifier appears in more than one split', not overlaps)
    for split in ['train', 'eval', 'holdout']:
        part = parts[split]
        start, end = SPLIT_WINDOWS[split]
        add('split nonempty ' + split, str(len(part)), 'nonempty split', len(part) > 0)
        add('split window ' + split, str(part[TIME_COL].min()) + ' to ' + str(part[TIME_COL].max()), 'half-open window starting ' + str(start.date()) + ' and ending before ' + str(end.date()), bool(len(part) > 0 and part[TIME_COL].ge(start).all() and part[TIME_COL].lt(end).all()))
        add('split target binary ' + split, str(sorted(part[TARGET].dropna().unique().tolist())), 'binary 0 and 1 target with no missing values', bool(part[TARGET].notna().all() and part[TARGET].isin([0, 1]).all()))

    _fail(checks, headers, src.name)

    for split, path in [('train', output / 'public' / 'train.csv'), ('eval', output / 'public' / 'eval.csv'), ('holdout', output / 'private' / 'holdout.csv')]:
        part = parts[split].copy()
        part[TIME_COL] = part[TIME_COL].dt.strftime('%Y-%m-%d')
        part.to_csv(path, index=False, na_rep='')

    return checks
