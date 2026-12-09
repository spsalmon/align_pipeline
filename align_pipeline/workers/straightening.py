import logging
import os
import pickle

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import align_toolbox  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from align_toolbox.foundation import binary_image  # noqa: E402
from align_toolbox.foundation import image_handling  # noqa: E402
from align_toolbox.foundation.image_handling import check_if_stack  # noqa: E402
from align_toolbox.straightening import Warper  # noqa: E402
from joblib import Parallel  # noqa: E402
from joblib import delayed  # noqa: E402
from joblib import parallel_config  # noqa: E402
from scipy.ndimage import binary_fill_holes  # noqa: E402
from tifffile import imwrite  # noqa: E402

from align_pipeline import utils  # noqa: E402

# from threadpoolctl import threadpool_limits, threadpool_info

cv2.setNumThreads(1)

# def start_logger_if_necessary(level=logging.DEBUG):
#     logger = logging.getLogger("mylogger")
#     if len(logger.handlers) == 0:
#         logger.setLevel(level)
#         sh = logging.StreamHandler()
#         sh.setFormatter(logging.Formatter("%(levelname)s - %(asctime)s - %(message)s"))
#         logger.addHandler(sh)
#     return logger


def mask_preprocessing(mask):
    if mask.ndim == 2:
        mask = binary_fill_holes(mask)
        mask = cv2.medianBlur(mask.astype(np.uint8), 5)
        mask = binary_image.get_biggest_object(mask)
        return mask

    # find mean mask size for each plane
    mask = np.array([binary_image.get_biggest_object(m) for m in mask])

    sum_mask = [np.sum(m) for m in mask]
    # remove zeros
    sum_mask = [s for s in sum_mask if s != 0]
    mean_mask_size = np.mean(sum_mask)

    # remove planes with masks that are too small
    for i, m in enumerate(mask):
        if np.sum(m) < mean_mask_size * 0.8:
            mask[i] = np.zeros(m.shape, dtype=np.uint8)

    # remove small holes and median blur
    mask = np.array([binary_fill_holes(m) for m in mask]).astype(np.uint8)
    mask = np.array([cv2.medianBlur(m, 5) for m in mask])
    return mask


def image_preprocessing(image, keep_biggest_object=False):
    if isinstance(image, dict):
        for key in image:
            image[key] = image_preprocessing(image[key], keep_biggest_object)
        return image

    if image.ndim == 2:
        if (np.unique(image).size == 2) and keep_biggest_object:
            image = binary_image.get_biggest_object(image)
            image = binary_fill_holes(image)
        return image

    if (np.unique(image).size == 2) and keep_biggest_object:
        image = np.array([binary_image.get_biggest_object(i) for i in image])
        image = np.array([binary_fill_holes(i) for i in image])
    return image


def straighten_and_save(
    source_image_path,
    source_image_channels,
    mask_path,
    output_path,
    is_stack=False,
    channel_to_allign=None,
    keep_biggest_object=False,
    alignment_image_path=None,
    alignment_channel=None,
    cached_entry=None,
):
    """Straighten image and save to output_path.

    For stacks, planes are registered to each other using an alignment image.
    By default it is the first straightened channel (or the mask itself when
    straightening a mask); alignment_image_path/alignment_channel override it,
    so blocks straightened with the same mask and alignment image produce the
    same warp and therefore the same output shape.

    cached_entry is the (fingerprint, warper) the warper cache holds for this
    mask and alignment image, or None. The cached warper is used when its
    fingerprint still matches the files. Returns a warper cache record
    (key, fingerprint, warper) when a new warper was computed, else None.
    """

    new_record = None
    try:
        key = warper_cache_key(
            source_image_path,
            source_image_channels,
            mask_path,
            is_stack,
            channel_to_allign,
            alignment_image_path,
            alignment_channel,
        )
        fingerprint = warper_fingerprint(key, is_stack, keep_biggest_object)
        warper = None
        if cached_entry is not None and cached_entry[0] == fingerprint:
            warper = cached_entry[1]

        if alignment_image_path == source_image_path and alignment_channel is not None:
            channel_to_allign = alignment_channel
            alignment_image_path = None
        if channel_to_allign is None and source_image_channels is not None:
            channel_to_allign = source_image_channels[0]

        mask = image_handling.read_tiff_file(mask_path)
        mask = mask_preprocessing(mask)

        if source_image_path == mask_path:
            preprocessed_mask = image_preprocessing(mask, keep_biggest_object)
            if is_stack:
                # Create dictionary structure for stack images
                image = {"allign": preprocessed_mask, "straighten": preprocessed_mask}
            else:
                image = preprocessed_mask
        else:
            image = get_image(
                source_image_path,
                mask,
                is_stack,
                channel_to_allign,
                source_image_channels,
            )
            image = image_preprocessing(image, keep_biggest_object)

        # the alignment image is only needed to build a warper
        if is_stack and alignment_image_path is not None and warper is None:
            image["allign"] = get_alignment_image(
                alignment_image_path, alignment_channel
            )

        try:
            if is_stack:
                straightened_image, used_warper = straighten_zstack_image(
                    image, mask, warper
                )
            else:
                straightened_image, used_warper = straighten_2D_image(
                    image, mask, warper
                )
            if warper is None:
                new_record = (key, fingerprint, used_warper)
        except Exception:
            if isinstance(image, dict):
                image = image["straighten"]

            straightened_image = np.zeros_like(image).astype(np.uint8)
            # single-channel stacks are ZYX, add the C axis so it is written as ZCYX;
            # multichannel stacks are already ZCYX
            if is_stack and straightened_image.ndim == 3:
                straightened_image = straightened_image[:, np.newaxis, ...]
    except Exception:
        n_channels = len(source_image_channels) if source_image_channels else 1
        straightened_image = np.zeros((n_channels, 128, 128)).astype(np.uint8).squeeze()

    if straightened_image.ndim == 2:
        imwrite(
            output_path,
            straightened_image,
            imagej=True,
            compression="zlib",
            metadata={"axes": "YX"},
        )

    elif straightened_image.ndim == 3:
        imwrite(
            output_path,
            straightened_image,
            imagej=True,
            compression="zlib",
            metadata={"axes": "ZYX"},
        )
    else:
        imwrite(
            output_path,
            straightened_image,
            imagej=True,
            compression="zlib",
            metadata={"axes": "ZCYX"},
        )
    return new_record


# ---- Warper cache ----
# Blocks straightened with the same mask and alignment image compute the same
# warper, which is the slow part of straightening. With cache_warper, warpers
# are kept in a single append-only file per mask directory
# (<mask_dir>_warpers.pkl): each record is (version, key, fingerprint, warper),
# later records override earlier ones, and a fingerprint of the input files
# invalidates warpers whose mask or alignment image changed.

WARPER_CACHE_VERSION = 1


def warper_cache_path(mask_path):
    mask_dir = os.path.dirname(os.path.abspath(mask_path))
    return os.path.join(
        os.path.dirname(mask_dir), f"{os.path.basename(mask_dir)}_warpers.pkl"
    )


def warper_cache_key(
    source_image_path,
    source_image_channels,
    mask_path,
    is_stack,
    channel_to_allign,
    alignment_image_path,
    alignment_channel,
):
    """(mask, alignment image, alignment channel) a warper is computed from.

    Mirrors straighten_and_save: 2D warpers depend on the mask only, stacks are
    registered on the alignment image, else on the first straightened channel,
    else on the mask itself."""
    if not is_stack:
        return (mask_path, None, None)
    if alignment_image_path is not None:
        return (mask_path, alignment_image_path, alignment_channel)
    if source_image_path == mask_path:
        return (mask_path, mask_path, None)
    if channel_to_allign is None and source_image_channels is not None:
        channel_to_allign = source_image_channels[0]
    return (mask_path, source_image_path, channel_to_allign)


def _file_signature(path):
    stat = os.stat(path)
    return (stat.st_mtime_ns, stat.st_size)


def warper_fingerprint(key, is_stack, keep_biggest_object):
    mask_path, alignment_path, _ = key
    return (
        _file_signature(mask_path),
        _file_signature(alignment_path) if alignment_path is not None else None,
        is_stack,
        keep_biggest_object,
        align_toolbox.__version__,
    )


def load_warper_cache(path):
    """Read the cache into {key: (fingerprint, warper)}.

    A record cut short by a killed job is dropped and truncated from the file,
    so later appends stay readable. Returns the cache and its record count."""
    cache = {}
    n_records = 0
    if not os.path.exists(path):
        return cache, n_records
    with open(path, "rb") as f:
        good_offset = 0
        while True:
            try:
                version, key, fingerprint, warper = pickle.load(f)
            except EOFError:
                break
            except Exception:
                logging.warning(
                    f"Warper cache {path} has an unreadable record at byte "
                    f"{good_offset}, dropping it and what follows."
                )
                break
            good_offset = f.tell()
            n_records += 1
            if version == WARPER_CACHE_VERSION:
                cache[key] = (fingerprint, warper)
    if good_offset < os.path.getsize(path):
        with open(path, "r+b") as f:
            f.truncate(good_offset)
    return cache, n_records


def write_warper_cache(path, cache):
    """Rewrite the cache with one record per key."""
    tmp_path = f"{path}.tmp{os.getpid()}"
    with open(tmp_path, "wb") as f:
        for key, (fingerprint, warper) in cache.items():
            pickle.dump((WARPER_CACHE_VERSION, key, fingerprint, warper), f)
    os.replace(tmp_path, path)


def get_image(
    source_image_path, mask, is_stack, channel_to_allign, source_image_channels
):
    """Get the image to be straightened."""
    if source_image_path is None:
        return mask

    if is_stack:
        full_image = image_handling.read_tiff_file(source_image_path)
        return {
            "allign": full_image[:, channel_to_allign, ...].squeeze(),
            "straighten": full_image[:, source_image_channels, ...].squeeze(),
        }
    else:
        return image_handling.read_tiff_file(
            source_image_path, channels_to_keep=source_image_channels
        )


def get_alignment_image(alignment_image_path, alignment_channel):
    """Read the stack used to register planes, keeping a single channel."""
    image = image_handling.read_tiff_file(alignment_image_path)
    if alignment_channel is not None:
        image = image[:, alignment_channel, ...]
    return image.squeeze()


def straighten_zstack_image(image, mask, warper=None):
    """Straighten each plane of a zstack image, returning it with its warper."""
    if np.unique(image["straighten"]).size == 2:
        interpolation_order = 0
    else:
        interpolation_order = 1
    if warper is None:
        warper = Warper.from_img(image["allign"], mask)
    if image["straighten"].ndim > 3:
        straightened_channels = [
            warper.warp_3D_img(
                image["straighten"][:, channel, ...],
                interpolation_order=interpolation_order,
                preserve_range=True,
                preserve_dtype=True,
            )
            for channel in range(image["straighten"].shape[1])
        ]
    else:
        straightened_channels = [
            warper.warp_3D_img(
                image["straighten"],
                interpolation_order=interpolation_order,
                preserve_range=True,
                preserve_dtype=True,
            )
        ]
    return np.stack(straightened_channels, axis=1).astype(np.uint16), warper


def straighten_2D_image(image, mask, warper=None):
    """Straighten a 2D image, returning it with its warper."""
    # set interpolation order to 0 if the image is binary
    if np.unique(image).size == 2:
        interpolation_order = 0
    else:
        interpolation_order = 1

    if warper is None:
        warper = Warper.from_img(image[0] if image.ndim == 3 else image, mask)
    if image.ndim == 3:
        straightened_channels = [
            warper.warp_2D_img(
                image[channel, ...],
                0,
                interpolation_order=interpolation_order,
                preserve_range=True,
                preserve_dtype=True,
            )
            for channel in range(image.shape[0])
        ]
        return np.stack(straightened_channels, axis=0).astype(np.uint16), warper
    return (
        warper.warp_2D_img(
            image,
            0,
            interpolation_order=interpolation_order,
            preserve_range=True,
            preserve_dtype=True,
        ).astype(np.uint16),
        warper,
    )


def main(input_pickle, output_pickle, block_config, n_jobs):
    block_config = utils.load_pickles(block_config)[0]
    logging.debug(f"Using block_config: {block_config}")

    input_files, output_files = utils.load_pickles(input_pickle, output_pickle)
    source_files = [f["source_image_path"] for f in input_files]
    mask_files = [f["mask_path"] for f in input_files]
    alignment_files = [f.get("alignment_image_path") for f in input_files]
    os.makedirs(os.path.dirname(output_files[0]), exist_ok=True)

    is_stack, (z_dim, t_dim) = check_if_stack(
        source_files[0], channels_to_keep=block_config["straightening_source"][1]
    )
    assert not (
        t_dim > 1 and z_dim > 1
    ), "4D images with both time and z dimensions are not supported yet."
    keep_biggest_object = block_config.get("keep_biggest_object", False)
    channel_to_allign = block_config.get("channel_to_allign", None)
    alignment = block_config.get("straightening_alignment")
    alignment_channel = alignment[1] if alignment is not None else None

    # allows us to request the same number of cores and not run into OOM issues when straightening big stacks
    # temporary fix
    n_jobs = n_jobs if not is_stack else n_jobs // 4

    cache_warper = block_config.get("cache_warper", False)
    cache, cache_path, n_records = {}, None, 0
    if cache_warper:
        cache_path = warper_cache_path(mask_files[0])
        cache, n_records = load_warper_cache(cache_path)
        logging.info(f"Loaded {len(cache)} cached warpers from {cache_path}")

    def cached_entry(source_file, mask_file, alignment_file):
        if not cache:
            return None
        key = warper_cache_key(
            source_file,
            block_config["straightening_source"][1],
            mask_file,
            is_stack,
            channel_to_allign,
            alignment_file,
            alignment_channel,
        )
        return cache.get(key)

    with parallel_config(backend="loky", n_jobs=n_jobs, inner_max_num_threads=1):
        records = Parallel(return_as="generator_unordered")(
            delayed(straighten_and_save)(
                source_file,
                block_config["straightening_source"][1],
                mask_file,
                output_path,
                is_stack=is_stack,
                channel_to_allign=channel_to_allign,
                keep_biggest_object=keep_biggest_object,
                alignment_image_path=alignment_file,
                alignment_channel=alignment_channel,
                cached_entry=cached_entry(source_file, mask_file, alignment_file),
            )
            for source_file, mask_file, alignment_file, output_path in zip(
                source_files, mask_files, alignment_files, output_files
            )
        )
        if not cache_warper:
            for _ in records:
                pass
            return
        n_new = append_warper_records(cache_path, cache, records)

    n_records += n_new
    logging.info(f"Cached {n_new} new warpers in {cache_path}")
    # superseded records (e.g. after re-segmenting) only grow the file
    if n_records > 2 * len(cache):
        write_warper_cache(cache_path, cache)


def append_warper_records(cache_path, cache, records):
    """Append each new warper to the cache file as soon as it is computed, so a
    killed job keeps the work done so far."""
    n_new = 0
    try:
        f = open(cache_path, "ab")
    except OSError as e:
        logging.warning(f"Cannot write warper cache {cache_path}: {e}")
        f = None
    try:
        for record in records:
            if record is None:
                continue
            key, fingerprint, warper = record
            cache[key] = (fingerprint, warper)
            if f is not None:
                f.write(pickle.dumps((WARPER_CACHE_VERSION, key, fingerprint, warper)))
                f.flush()
                n_new += 1
    finally:
        if f is not None:
            f.close()
    return n_new


if __name__ == "__main__":
    args = utils.basic_get_args()
    main(args.input, args.output, args.block_config, args.n_jobs)
