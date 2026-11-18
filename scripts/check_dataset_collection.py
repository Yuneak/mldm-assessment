"""Exercise collection in a clean temporary folder without touching project data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import os
import runpy

project = Path(__file__).resolve().parents[1]
collector = project / 'scripts/collect_clustering_dataset.py'
expected_hash = hashlib.sha256((project / 'data/clustering/marketing_campaign.csv').read_bytes()).hexdigest()
original_cwd = Path.cwd()
try:
    with TemporaryDirectory(prefix='mldm_collection_check_') as scratch:
        cwd_patch = patch("pathlib.Path.cwd", return_value=Path(scratch))
        cwd_patch.start()
        result = runpy.run_path(str(collector))
        csv_path = result['DATA_FILE']
        assert csv_path == Path(scratch).resolve() / 'data/clustering/marketing_campaign.csv'
        assert result['record_count'] == 2240
        assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == expected_hash
        with patch('urllib.request.urlopen', side_effect=AssertionError('Unexpected network call')):
            cached = runpy.run_path(str(collector))
            assert 'Reused' in cached['collection_status']
            # Remove only the CSV created in this isolated temporary directory.
            assert csv_path.parent == Path(scratch).resolve() / 'data/clustering'
            csv_path.unlink()
            restored = runpy.run_path(str(collector))
            assert 'Restored' in restored['collection_status']
            assert hashlib.sha256(csv_path.read_bytes()).hexdigest() == expected_hash
        cwd_patch.stop()
        print('Passed: fresh download, portable path, source fingerprint, offline reuse and ZIP recovery.')
finally:
    os.chdir(original_cwd)
