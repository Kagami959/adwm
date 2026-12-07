"""Message layout and evidence-based receiver decisions from Section III."""

from math import isfinite
from statistics import mean

PAYLOAD_BITS = 8
ACOUSTIC_THRESHOLD = 0.73
DURATION_THRESHOLD = 0.30


def _valid_bits(value, length):
    return isinstance(value, str) and len(value) == length and set(value) <= {"0", "1"}


def crc8(data):
    """Calculate CRC-8 with polynomial 0x07 and a zero initial value."""
    checksum = 0
    for byte in data:
        checksum ^= byte
        for _ in range(8):
            high_bit = checksum & 0x80
            checksum = (checksum << 1) & 0xFF
            if high_bit:
                checksum ^= 0x07
    return checksum


def encode_payload(payload):
    """Return the 16 acoustic bits in checksum-first order."""
    if not _valid_bits(payload, PAYLOAD_BITS):
        raise ValueError("Expected an eight-bit binary payload")
    checksum = crc8(bytes([int(payload, 2)]))
    return f"{checksum:08b}{payload}"


def unpack_acoustic_message(message):
    """Return the decoded payload and whether its checksum matches."""
    if not _valid_bits(message, 2 * PAYLOAD_BITS):
        raise ValueError("Expected a 16-bit acoustic message")
    payload = message[PAYLOAD_BITS:]
    return payload, message == encode_payload(payload)


def polarity(duration):
    """Positive values favor bit 1 and negative values favor bit 0."""
    dist_zero = abs(duration - 4 * round(duration / 4))
    dist_one = abs(duration - (4 * round((duration - 2) / 4) + 2))
    return dist_zero - dist_one


def duration_candidate(durations):
    """Return (payload, confidence), or (None, None) for invalid extraction."""
    if durations is None:
        return None, None
    values = [float(duration) for duration in durations]
    if len(values) < PAYLOAD_BITS or not all(map(isfinite, values)):
        return None, None
    scores = [polarity(duration) for duration in values]
    payload = "".join(
        "1" if sum(scores[index::PAYLOAD_BITS]) > 0 else "0"
        for index in range(PAYLOAD_BITS)
    )
    return payload, mean(abs(score) for score in scores)


def accepts_acoustic(candidate, threshold=ACOUSTIC_THRESHOLD):
    return (
        bool(candidate)
        and _valid_bits(candidate.get("P_v"), PAYLOAD_BITS)
        and candidate.get("crc_ok") is True
        and candidate.get("presence", 0.0) > threshold
    )


def recover_payload(
    acoustic, durations, acoustic_threshold=ACOUSTIC_THRESHOLD,
    duration_threshold=DURATION_THRESHOLD,
):
    """Return the payload and the acoustic, duration, or abstain decision."""
    if accepts_acoustic(acoustic, acoustic_threshold):
        return acoustic["P_v"], "acoustic"
    payload, confidence = duration_candidate(durations)
    if confidence is not None and confidence > duration_threshold:
        return payload, "duration"
    return None, "abstain"
