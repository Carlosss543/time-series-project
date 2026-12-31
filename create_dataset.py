from pathlib import Path
import pandas as pd
import numpy as np
import torch

set_dir = Path("./physionet_2012/set-a")
outcomes_dir = Path("./physionet_2012/Outcomes-a.txt")

features = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin",
    "Cholesterol", "Creatinine", "DiasABP", "FiO2",
    "GCS", "Glucose", "HCO3", "HCT", "HR", "K",
    "Lactate", "MAP", "Mg", "Na", "PaCO2", "PaO2",
    "Platelets", "RespRate", "SaO2", "SysABP", "Temp",
    "TroponinI", "TroponinT", "Urine", "WBC", "Weight", "pH"
]

merges = {
    "NIDiasABP": "DiasABP",
    "NIMAP": "MAP",
    "NISysABP": "SysABP"
}

def compute_delta(mask, times):
    T, D = mask.shape
    delta = torch.zeros((T, D), dtype=torch.float32)
    for t in range(1, T):
        delta[t] = times[t] - times[t - 1] + (1 - mask[t - 1]) * delta[t - 1]
    return delta

outcomes = pd.read_csv(outcomes_dir).set_index("RecordID")

time_series, masks, deltas = [], [], []
mortality_task, all_tasks = [], []

for file in sorted(set_dir.glob("*.txt")):
    # create the labels
    patient_id = int(file.stem)
    in_hostpital_mortality = outcomes.loc[patient_id, "In-hospital_death"]
    los_less_than_three = 0 < outcomes.loc[patient_id, "Length_of_stay"] < 3
    saps_i = outcomes.loc[patient_id, "SAPS-I"]
    sofa = outcomes.loc[patient_id, "SOFA"]

    mortality_task.append(in_hostpital_mortality)
    all_tasks.append([in_hostpital_mortality, los_less_than_three, saps_i, sofa]) # A CORRIGER

    # create the time serie, the mask and the deltas
    df = pd.read_csv(file)

    df["Parameter"] = df["Parameter"].replace(merges) # merge the non invasive and invasive measures
    df = df[df["Parameter"].isin(features)] # keep only the 33 features listed above
    df = df.replace(-1, np.nan) # consider the -1 as missing values

    table = df.pivot_table(index="Time", columns="Parameter", values="Value", aggfunc="last") # aggfunc="last" means that if multiple values exist for a single timestep and parameter we keep the last one
    table = table.reindex(columns=features)

    time_serie = torch.tensor(table.values, dtype=torch.float32)

    mask = (~torch.isnan(time_serie)).float()

    times = torch.tensor([int(t.split(":")[0]) + int(t.split(":")[1]) / 60 for t in table.index], dtype=torch.float32) # convert h:min in h
    delta = compute_delta(mask, times)

    time_series.append(time_serie)
    masks.append(mask)
    deltas.append(delta)


# convert the lists into tensors with padding in order to have the same size everywhere

N = len(time_series)
max_T = max([len(time_serie) for time_serie in time_series])
D = len(features)

X = torch.full((N, max_T, D), float("nan"), dtype=torch.float32)
M = torch.zeros((N, max_T, D), dtype=torch.float32)
Delta = torch.zeros((N, max_T, D), dtype=torch.float32)

for i in range(N):
    T = time_series[i].shape[0]

    X[i, :T, :] = time_series[i]
    M[i, :T, :] = masks[i]
    Delta[i, :T, :] = deltas[i]

lengths = torch.tensor([x.shape[0] for x in time_series], dtype=torch.long)

mortality_task = torch.tensor(mortality_task, dtype=torch.float32)

dataset = {
    "X": X,
    "M": M,
    "Delta": Delta,
    "mortality_task": mortality_task,
    "features": features,
    "lengths": lengths,
}

torch.save(dataset, "./physionet_2012/physionet_filtered.pt")
