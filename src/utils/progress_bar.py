# src/utils/progress_bar.py
import tqdm



# Apply the patch immediately when this module is imported.
progress_bar = tqdm.tqdm
progress_range = tqdm.trange


# The identity function returns the iterable as is, effectively disabling the progress bar.

def identity_function(x, *args, **kwargs):
    return x

def range_function(*args, **kwargs):
    return range(*args)
tqdm.tqdm = identity_function
tqdm.trange = range_function