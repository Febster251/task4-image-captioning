# Dataset_split.py

import random
import logging

logger = logging.getLogger(__name__)

#------- Split Grouped Images into Train/Val/Test -------
def split_dataset(grouped: dict, seed: int = 42):
    """
    Split image filenames into train/val/test sets at the IMAGE level,
    so all captions belonging to one image stay in the same split
    (prevents data leakage — see Section 2 of the brief).

    Returns (train, val, test) in that order — see FIX 1 below.
    """
    # FIX 1b: sort before shuffling.
    # grouped.keys() comes out in pandas groupby order. That is stable in
    # practice, but it is not something the split should depend on — sorting
    # first means the shuffle has an identical starting point on any machine,
    # any pandas version, any dataset load order. Combined with the fixed seed,
    # the split is now genuinely reproducible.
    filenames = sorted(grouped.keys())

    random.seed(seed)
    random.shuffle(filenames)

    Total = len(filenames)
    Train_end = int(Total * 0.8)
    Val_end = Train_end + int(Total * 0.1)

    Train_Filenames = filenames[:Train_end]
    Val_Filenames = filenames[Train_end:Val_end]
    Test_Filenames = filenames[Val_end:]

    # FIX 1c: prove the splits do not overlap.
    # An image appearing in two splits is the single worst thing that can
    # happen here and it produces no error message — just a BLEU score that
    # is too good. Cheap to assert, so assert it.
    assert not (set(Train_Filenames) & set(Val_Filenames)), "train/val overlap"
    assert not (set(Train_Filenames) & set(Test_Filenames)), "train/test overlap"
    assert not (set(Val_Filenames) & set(Test_Filenames)), "val/test overlap"
    assert len(Train_Filenames) + len(Val_Filenames) + len(Test_Filenames) == Total

    logger.info(
        f"Split {Total} images: "
        f"{len(Train_Filenames)} Train, "
        f"{len(Val_Filenames)} Val, "
        f"{len(Test_Filenames)} Test"
    )

    # FIX 1a: return in train/val/test order.
    #
    # This used to be `return Train_Filenames, Test_Filenames, Val_Filenames`
    # while the caller unpacked `train_ids, val_ids, test_ids = split_dataset(...)`.
    # Both val and test are 10% of the data, so nothing crashed and no shape
    # mismatch appeared — the two sets were simply swapped everywhere
    # downstream. That meant the best checkpoint was selected using the TEST
    # set (leakage: the test set influenced a training decision) and the
    # reported BLEU was measured on the VALIDATION set.
    #
    # train/val/test is also the conventional order everyone reading this
    # will assume, which is why the original was so easy to get wrong.
    return Train_Filenames, Val_Filenames, Test_Filenames
