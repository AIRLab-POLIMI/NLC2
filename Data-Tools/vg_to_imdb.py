"""Write imdb_<size>.h5: ids, metadata positions and sizes of the VG images found on disk.

Heights and widths are stored as original and after resizing the longest side
to --image_size. The "images" dataset is a placeholder; pixels are not stored.

Usage:
    python vg_to_imdb.py --image_dir VG/images --metadata_input VG/image_data.json --imh5_dir . --image_size 1024
"""

import argparse
import os
import json
from queue import Queue
from threading import Thread, Lock

import h5py
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm


def add_images(im_data, h5_file, args):

    # Phase 1: find the images on disk, skipping known corrupted files
    print('[1/3] Scanning image files...')
    fns, ids, idx = [], [], []
    corrupted_ims = {'1592.jpg', '1722.jpg', '4616.jpg', '4617.jpg'}

    for i, img in enumerate(tqdm(im_data, desc='  Scanning', unit='img', dynamic_ncols=True)):
        basename = str(img['image_id']) + '.jpg'
        if basename in corrupted_ims:
            continue
        filename = os.path.join(args.image_dir, basename)
        if os.path.exists(filename):
            fns.append(filename)
            ids.append(img['image_id'])
            idx.append(i)

    n_skipped = len(im_data) - len(fns)
    print(f'  → {len(fns)} images found, {n_skipped} skipped/missing.\n')

    # Phase 2: allocate the HDF5 datasets
    print('[2/3] Allocating HDF5 datasets...')

    ids_arr = np.array(ids, dtype=np.int32)
    idx_arr = np.array(idx, dtype=np.int32)
    h5_file.create_dataset('image_ids', data=ids_arr)
    h5_file.create_dataset('valid_idx', data=idx_arr)

    num_images = len(fns)
    shape = (num_images, 1)
    image_dset = h5_file.create_dataset('images', shape, dtype=np.uint8)
    print(f'  → "images" dataset: shape={shape}, dtype=uint8')

    original_heights = np.zeros(num_images, dtype=np.int32)
    original_widths  = np.zeros(num_images, dtype=np.int32)
    image_heights    = np.zeros(num_images, dtype=np.int32)
    image_widths     = np.zeros(num_images, dtype=np.int32)
    print(f'  → Metadata arrays allocated.\n')

    # Image.Resampling exists from Pillow 9.1; older versions use Image.BILINEAR.
    try:
        resample = Image.Resampling.BILINEAR
    except AttributeError:
        resample = Image.BILINEAR

    # Phase 3: read the image sizes in worker threads
    print(f'[3/3] Processing {num_images} images with {args.num_workers} workers...')

    lock = Lock()
    q = Queue()
    for i, fn in enumerate(fns):
        q.put((i, fn))

    error_count = 0

    with tqdm(total=num_images, desc='  Encoding images', unit='img',
              dynamic_ncols=True) as pbar:

        def worker():
            nonlocal error_count
            while True:
                i, filename = q.get()
                try:
                    pil_img = Image.open(filename)
                    pil_img = ImageOps.exif_transpose(pil_img).convert('RGB')
                    H0, W0  = pil_img.height, pil_img.width

                    scale = float(args.image_size) / max(H0, W0)
                    new_W = round(W0 * scale)
                    new_H = round(H0 * scale)
                    pil_img = pil_img.resize((new_W, new_H), resample)

                    img    = np.array(pil_img)
                    H, W   = img.shape[0], img.shape[1]
                    img    = img[:, :, ::-1].copy()   # RGB → BGR

                    with lock:
                        original_heights[i] = H0
                        original_widths[i]  = W0
                        image_heights[i]    = H
                        image_widths[i]     = W

                except Exception as e:
                    # tqdm.write is thread-safe and won't corrupt the bar
                    tqdm.write(f'  [!] Error on {os.path.basename(filename)}: {e}')
                    with lock:
                        error_count += 1

                finally:
                    pbar.update(1)   # always tick, even on error
                    q.task_done()

        for _ in range(args.num_workers):
            t = Thread(target=worker, daemon=True)
            t.start()

        q.join()

    if error_count:
        print(f'  → Finished with {error_count} error(s) out of {num_images} images.')
    else:
        print(f'  → All {num_images} images processed successfully.\n')

    print('[+] Writing metadata arrays...')
    for name, arr in [('image_heights',    image_heights),
                      ('image_widths',     image_widths),
                      ('original_heights', original_heights),
                      ('original_widths',  original_widths)]:
        h5_file.create_dataset(name, data=arr)
        print(f'  → "{name}" written.')

    return fns


def main(args):
    print(f'\nLoading metadata: {args.metadata_input}')
    with open(args.metadata_input, 'r', encoding='utf-8') as f:
        im_metadata = json.load(f)
    print(f'  → {len(im_metadata)} image records loaded.\n')

    h5_fn   = f'imdb_{args.image_size}.h5'
    h5_path = os.path.join(args.imh5_dir, h5_fn)
    print(f'Output file: {h5_path}\n')

    with h5py.File(h5_path, 'w') as h5_file:
        add_images(im_metadata, h5_file, args)

    print(f'\n✓ Done. HDF5 saved to: {h5_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir',       default='VG/images')
    parser.add_argument('--image_size',      default=1024, type=int)
    parser.add_argument('--imh5_dir',        default='.')
    parser.add_argument('--num_workers',     default=20, type=int)
    parser.add_argument('--metadata_input',  default='VG/image_data.json', type=str)

    args = parser.parse_args()
    main(args)
