"""Read the MAIAC arrays used by the Hanoi experiments."""

import struct
import zlib

import numpy as np

HANOI = (977, 1177, 953, 1153)  # Tile rows and columns, end exclusive.


def read(path, crop=None):
    """Return 550 nm AOD and cloud flags, ordered by overpass layer.

    This reader supports the compressed HDF4 layout of the staged tiles.
    AOD that fails the quality screen is represented by NaN.
    """
    data = path.read_bytes()

    # HDF4 stores a linked list of descriptor blocks after its four-byte magic.
    # Each descriptor maps a (tag, reference) pair to a byte range in the file.
    descriptors = {}
    offset = 4
    while offset:
        count, next_offset = struct.unpack_from(">HI", data, offset)
        start = offset + 6
        entries = data[start:start + 12 * count]
        for tag, ref, start_byte, length in struct.iter_unpack(">HHII", entries):
            descriptors[tag, ref] = data[start_byte:start_byte + length]
        offset = next_offset

    def read_layer(name, dtype):
        # Tag 1965 identifies a Vgroup. Follow its numeric data group (720)
        # to the dimensions (701) and compressed data descriptor (702).
        for (tag, _), group in descriptors.items():
            if tag != 1965 or name + b"\x00" not in group:
                continue
            count = int.from_bytes(group[:2], "big")
            tags = struct.unpack_from(f">{count}H", group, 2)
            refs = struct.unpack_from(f">{count}H", group, 2 + 2 * count)
            members = dict(zip(tags, refs))
            numeric_group = descriptors[720, members[720]]
            indexes = dict(struct.iter_unpack(">HH", numeric_group))
            shape = struct.unpack_from(">III", descriptors[701, indexes[701]], 2)

            # The special descriptor points to the deflate-compressed bytes.
            special = descriptors[17086, indexes[702]]
            flag, byte_count, ref = struct.unpack_from(">H2xIH", special)
            raw = zlib.decompress(descriptors[40, ref])
            if flag != 3 or len(raw) != byte_count or byte_count != 2 * np.prod(shape):
                raise ValueError(f"Unexpected MAIAC array layout for {name!r} in {path}")
            values = np.frombuffer(raw, dtype=dtype).reshape(shape)
            if crop is not None:
                top, bottom, left, right = crop
                return values[:, top:bottom, left:right]
            return values
        raise ValueError(f"Missing MAIAC array {name!r} in {path}")

    # The stored AOD is a signed integer. QA is an unsigned bit field.
    raw_aod = read_layer(b"Optical_Depth_055", ">i2")
    qa = read_layer(b"AOD_QA", ">u2")
    cloud_class = qa & 7
    aod_quality = (qa >> 8) & 15

    # Keep clear, best-quality retrievals in the product's raw value range.
    # Cloud flags are returned separately so they can supply donor mask shapes.
    usable = (cloud_class == 1) & (aod_quality == 0)
    usable &= (raw_aod >= -100) & (raw_aod <= 8000)
    return np.where(usable, raw_aod * 0.001, np.nan), cloud_class == 3
