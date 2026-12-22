"""Independent scalar Philox4x32-10 and Box-Muller reference, no torch."""
import math
import struct
import sys


def words(seed, block, stage, group):
    mask = 0xffffffff
    a, b, c, d = group, stage, block & mask, block >> 32
    k0, k1 = seed & mask, seed >> 32
    for _ in range(10):
        hi0, lo0 = divmod(a * 0xd2511f53, 1 << 32)
        hi1, lo1 = divmod(c * 0xcd9e8d57, 1 << 32)
        a, b, c, d = hi1 ^ b ^ k0, lo1, hi0 ^ d ^ k1, lo0
        k0, k1 = (k0 + 0x9e3779b9) & mask, (k1 + 0xbb67ae85) & mask
    return a, b, c, d


def draws(seed, block):
    for stage, size in enumerate((80*63, 9, 9*16128)):
        for group in range((size+3)//4):
            u = [(v+.5)/2**32 for v in words(seed, block, stage, group)]
            if stage == 1:
                for j, value in enumerate(u):
                    i = group*4+j
                    if i < size:
                        yield 0. if not i else (value-.5)*math.tau
            else:
                for a, b in (u[:2], u[2:]):
                    r = math.sqrt(-2*math.log(a))
                    yield r*math.cos(math.tau*b)
                    yield r*math.sin(math.tau*b)


if __name__ == '__main__':
    values = list(draws(int(sys.argv[1]), int(sys.argv[2])))
    sys.stdout.buffer.write(struct.pack('<%df' % len(values), *values))
