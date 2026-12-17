import pytest
import os
import sys
from collections import namedtuple, OrderedDict
import numpy as np
import mne
from hypyp import utils, analyses, datasets


# Tests that fail on Windows for reasons inside the tests, measured on
# GitHub's windows-latest runner on 2026-12-16. They are marked here rather
# than in their own file, which belongs to the fNIRS code. Each entry gives
# the test file, the test name, the exception it raises and the reason. The
# marks are strict, so a fixed test turns the job red until its entry is
# removed.
WINDOWS_KNOWN_FAILURES = {
    ("test_fnirs.py", "test_list_files"): (
        AssertionError,
        "the test expects an absolute path to start with '/'",
    ),
    ("test_fnirs.py", "test_save_study_to_disk"): (
        PermissionError,
        "the test reopens an open NamedTemporaryFile, which Windows forbids",
    ),
    ("test_fnirs.py", "test_save_study_df_to_disk"): (
        PermissionError,
        "the test reopens an open NamedTemporaryFile, which Windows forbids",
    ),
}


def pytest_collection_modifyitems(config, items):
    """Mark the known Windows failures as strict expected failures."""
    if sys.platform != "win32":
        return
    for item in items:
        known = WINDOWS_KNOWN_FAILURES.get((item.path.name, item.name))
        if known is not None:
            raises, reason = known
            item.add_marker(
                pytest.mark.xfail(
                    raises=raises, strict=True, reason=f"Windows: {reason}"
                )
            )


@pytest.fixture(scope="module")
def epochs():
    """
    Loading data files & extracting sensor infos
    """
    epo1 = mne.read_epochs(datasets.eeg_epochs(participant=1), preload=True)
    epo2 = mne.read_epochs(datasets.eeg_epochs(participant=2), preload=True)
    mne.epochs.equalize_epoch_counts([epo1, epo2])
    epoch_merge = utils.merge(epo1, epo2)

    epochsTuple = namedtuple("epochs", ["epo1", "epo2", "epoch_merge"])

    return epochsTuple(epo1=epo1, epo2=epo2, epoch_merge=epoch_merge)


@pytest.fixture(scope="module")
def preprocessed_epochs():
    """
    Loading preprocessed test data for accorr optimization tests.
    """
    test_dir = os.path.dirname(__file__)
    data_dir = os.path.join(test_dir, "data")

    epo1 = mne.read_epochs(os.path.join(data_dir, "preproc_S1.fif"), preload=True)
    epo2 = mne.read_epochs(os.path.join(data_dir, "preproc_S2.fif"), preload=True)

    mne.epochs.equalize_epoch_counts([epo1, epo2])
    epoch_merge = utils.merge(epo1, epo2)

    preprocessedTuple = namedtuple(
        "preprocessed_epochs", ["pepo1", "pepo2", "pepochs_merge"]
    )
    return preprocessedTuple(pepo1=epo1, pepo2=epo2, pepochs_merge=epoch_merge)


@pytest.fixture(scope="module")
def complex_signal_raw(preprocessed_epochs):
    """
    Compute complex analytic signals in compute_sync format.

    Returns complex_signal_raw with shape (2, n_epochs, n_channels, n_freq, n_times),
    ready for passing directly to compute_sync().
    """
    freq_bands = OrderedDict({"Alpha-Low": [7.5, 11], "Alpha-High": [11.5, 13]})

    data_inter = np.array(
        [preprocessed_epochs.pepo1.get_data(), preprocessed_epochs.pepo2.get_data()]
    )
    sampling_rate = preprocessed_epochs.pepo1.info["sfreq"]

    return analyses.compute_freq_bands(
        data_inter,
        sampling_rate,
        freq_bands,
        filter_length=int(sampling_rate),
        l_trans_bandwidth=5.0,
        h_trans_bandwidth=5.0,
    )


@pytest.fixture(scope="module")
def complex_signal(complex_signal_raw):
    """
    Compute complex analytic signals in internal metric format.

    Returns complex_signal with shape (n_epochs, n_freq, 2*n_channels, n_times),
    ready for metric computation via ACCorr.compute() or accorr_reference().
    """
    n_epoch, n_ch, n_freq, n_samp = (
        complex_signal_raw.shape[1],
        complex_signal_raw.shape[2],
        complex_signal_raw.shape[3],
        complex_signal_raw.shape[4],
    )

    return complex_signal_raw.transpose((1, 3, 0, 2, 4)).reshape(
        n_epoch, n_freq, 2 * n_ch, n_samp
    )
