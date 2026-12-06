"""Feature engineering. The same function is applied to train and test so both
sets are built identically."""
import ipaddress

import numpy as np
import pandas as pd

from .config import GROUP_COL


def classify_ip(value) -> str:
    """Map an IP address to a coarse category (raw IPs are not used as features:
    almost none of the test IPs appear in the training set)."""
    if pd.isna(value) or str(value).upper() == "NONE":
        return "none"
    try:
        ip = ipaddress.ip_address(str(value))
    except ValueError:
        return "other"
    if ip.is_multicast:
        return "multicast"
    if ip.is_link_local:
        return "link-local"
    if ip.is_global:
        return "global"
    if ip.is_unspecified:
        return "unspecified"
    return "other"


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build packet-level and group-level (same second) features."""
    data = data.copy()

    # Missing IP (IEEE 802.15.4 Ack frames have no IP layer): keep the rows
    data["src_ip"] = data["src_ip"].fillna("NONE")
    data["dest_ip"] = data["dest_ip"].fillna("NONE")

    # Negative durations are invalid: clip to 0
    data["packet_duration"] = data["packet_duration"].clip(lower=0)

    # Packet-level features
    data["src_type"] = data["src_ip"].apply(classify_ip)
    data["dest_type"] = data["dest_ip"].apply(classify_ip)
    data["duration_log"] = np.log1p(data["packet_duration"])
    data["duration_per_byte"] = data["packet_duration"] / (data["length"] + 1)
    data["length_category"] = data["length"].astype(str)
    data["protocol_info"] = data["protocol"].astype(str) + "_" + data["info"].astype(str)

    # Traffic features: statistics over all packets captured in the same second
    group_stats = (
        data.groupby(GROUP_COL)
        .agg(
            burst_size=("packet_duration", "size"),
            group_mean_duration=("packet_duration", "mean"),
            group_std_duration=("packet_duration", "std"),
            group_max_duration=("packet_duration", "max"),
            group_mean_length=("length", "mean"),
            group_std_length=("length", "std"),
        )
        .fillna(0)
    )
    return data.join(group_stats, on=GROUP_COL)
