"""Paired visibility-study validation and statistics."""

from __future__ import annotations

from collections import Counter
from datetime import date
import math
from typing import Any,Iterable

ALLOWED_BINARY={"yes","no","uncertain"}


def validate_responses(rows: Iterable[dict[str,Any]], expected: set[str]) -> None:
    records=list(rows); ids=[row.get("blind_id","") for row in records]
    if len(ids)!=len(set(ids)): raise ValueError("duplicate blind IDs")
    if set(ids)!=expected: raise ValueError(f"missing={len(expected-set(ids))} unexpected={len(set(ids)-expected)}")
    for row in records:
        if row.get("ripple_like_present") not in ALLOWED_BINARY: raise ValueError("invalid ripple-like response")
        if row.get("at_least_two_coherent_bands") not in ALLOWED_BINARY or row.get("temporal_coherence") not in ALLOWED_BINARY or row.get("artifact_suspected") not in ALLOWED_BINARY: raise ValueError("invalid ternary response")
        if str(row.get("confidence")) not in {"1","2","3","4","5"} or str(row.get("band_visibility")) not in {"1","2","3","4","5"}: raise ValueError("invalid ordinal response")
        date.fromisoformat(str(row.get("session_date")))


def exact_mcnemar(conventional: list[bool], mad: list[bool]) -> dict[str,float|int]:
    if len(conventional)!=len(mad) or not conventional: raise ValueError("paired nonempty observations required")
    c_only=sum(c and not m for c,m in zip(conventional,mad)); m_only=sum(m and not c for c,m in zip(conventional,mad)); discordant=c_only+m_only
    if discordant:
        tail=sum(math.comb(discordant,k) for k in range(0,min(c_only,m_only)+1))/(2**discordant)
        p=min(1.0,2*tail)
    else: p=1.0
    differences=[int(m)-int(c) for c,m in zip(conventional,mad)]; estimate=sum(differences)/len(differences)
    # Paired percentile bootstrap with a fixed seed is used for an uncertainty
    # interval on risk difference; the exact test remains McNemar.
    import numpy as np
    rng=np.random.default_rng(731); sampled=[]; values=np.asarray(differences,float)
    for _ in range(10000): sampled.append(float(rng.choice(values,size=len(values),replace=True).mean()))
    low,high=np.quantile(sampled,[.025,.975])
    return {"conventional_only":c_only,"mad_only":m_only,"discordant_pairs":discordant,"risk_difference":estimate,"ci95_low":float(low),"ci95_high":float(high),"exact_p_value":p}


def paired_wilcoxon(conventional: list[float], mad: list[float]) -> dict[str,float]:
    if len(conventional)!=len(mad) or not conventional: raise ValueError("paired nonempty observations required")
    import numpy as np
    from scipy.stats import wilcoxon
    differences=np.asarray(mad,float)-np.asarray(conventional,float)
    result=wilcoxon(differences,zero_method="wilcox",alternative="two-sided") if np.any(differences) else None
    return {"median_paired_difference":float(np.median(differences)),"statistic":float(result.statistic) if result else 0.0,"p_value":float(result.pvalue) if result else 1.0}


def reviewer_agreement(left: list[str],right: list[str]) -> dict[str,float]:
    if len(left)!=len(right) or not left: raise ValueError("paired reviewer labels required")
    raw=sum(a==b for a,b in zip(left,right))/len(left); ca,cb=Counter(left),Counter(right)
    expected=sum(ca[label]*cb[label] for label in set(ca)|set(cb))/len(left)**2
    kappa=(raw-expected)/(1-expected) if expected<1 else (1.0 if raw==1 else math.nan)
    return {"raw_agreement":raw,"cohens_kappa":kappa}
