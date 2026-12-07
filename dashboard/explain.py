import numpy as np

def explain_rows(frame, reference, transformed, columns):
    """Observed feature deviations, not causal model attribution."""
    med=reference.median(); result=[]
    for values, scaled in zip(frame.to_numpy(),transformed):
        reasons=[]
        for j in np.argsort(-np.abs(scaled[:len(columns)])):
            if not np.isfinite(values[j]) or not np.isfinite(med.iloc[j]) or abs(scaled[j])<1e-8: continue
            reasons.append(f'{columns[j].replace("_"," ")}: {values[j]:.3g} vs training median {med.iloc[j]:.3g}')
            if len(reasons)==3: break
        result.append('; '.join(reasons) or 'Inspect combined feature pattern')
    return result
