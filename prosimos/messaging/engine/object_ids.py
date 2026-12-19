"""The run's keyed permutation of process numbers and per-type counters into opaque object IDs."""
import hashlib
import hmac
import secrets


def object_id_key(seed):
    if seed is None:
        return secrets.token_bytes(32)
    return hashlib.sha256(f"Prosimos/object-ids/{seed}".encode()).digest()


def permute_object_block(block, key, *, decrypt=False):
    """Permutes one unsigned 64-bit block, or recovers it by reversing the Feistel rounds."""
    left, right = divmod(block, 1 << 32)
    rounds = range(8)
    if decrypt:
        left, right = right, left
        rounds = reversed(rounds)
    for number in rounds:
        message = bytes([number]) + right.to_bytes(4, "big")
        mask = int.from_bytes(hmac.digest(key, message, "sha256")[:4], "big")
        left, right = right, left ^ mask
    if decrypt:
        left, right = right, left
    return (left << 32) | right
