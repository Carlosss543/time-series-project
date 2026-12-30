# import numpy as np
# import pandas as pd
# from pathlib import Path

# DATA_DIR = Path("./physionet_2012/set-a")
# OUTCOMES_FILE = Path("./physionet_2012/Outcomes-a.txt")

# FEATURES = [
#     "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin",
#     "Cholesterol", "Creatinine", "DiasABP", "FiO2",
#     "GCS", "Glucose", "HCO3", "HCT", "HR", "K",
#     "Lactate", "MAP", "Mg", "Na", "PaCO2", "PaO2",
#     "Platelets", "RespRate", "SaO2", "SysABP", "Temp",
#     "TroponinI", "TroponinT", "Urine", "WBC", "Weight", "pH"
# ]

# ALIASES = {
#     "NIDiasABP": "DiasABP",
#     "NIMAP": "MAP",
#     "NISysABP": "SysABP"
# }

# INVASIVE = {"DiasABP", "MAP", "SysABP"}

# outcomes = pd.read_csv(OUTCOMES_FILE).set_index("RecordID")

# def compute_delta(t, m):
#     delta = np.zeros_like(m)
#     for i in range(1, len(t)):
#         delta[i] = t[i] - t[i-1] + (1 - m[i-1]) * delta[i-1]
#     return delta

# sequences, masks, timestamps, deltas = [], [], [], []
# labels, patient_ids = [], []

# for file in sorted(DATA_DIR.glob("*.txt")):
#     patient_id = int(file.stem)
#     df = pd.read_csv(file)

#     df["Time"] = pd.to_timedelta(df["Time"].astype(str) + ":00").dt.total_seconds() / 3600

#     df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
#     df = df[df["Value"] != -1].dropna(subset=["Time", "Value"]) # consider the -1 as missing values
#     df = df.dropna(subset=["Time", "Value"]) # remove the lines where time or value are missing

#     df["OriginalParameter"] = df["Parameter"]
#     df["Parameter"] = df["Parameter"].replace(ALIASES)
#     df = df[df["Parameter"].isin(FEATURES)]

#     # Prefer invasive BP measurements when both exist
#     bp = df[df["Parameter"].isin(INVASIVE)]
#     non_bp = df[~df["Parameter"].isin(INVASIVE)]
#     selected_bp = []
#     for (_, feature), group in bp.groupby(["Time", "Parameter"]):
#         invasive = group[group["OriginalParameter"] == feature]
#         selected_bp.append(invasive if not invasive.empty else group)
#     df = pd.concat([non_bp] + selected_bp)

#     df = df.groupby(["Time", "Parameter"], as_index=False)["Value"].mean() # if there are multiple measurements for a single time and parameter, we take the mean

#     X = df.pivot(index="Time", columns="Parameter", values="Value").reindex(columns=FEATURES).sort_index() # convert to matrix form

#     sequences.append(X.to_numpy(dtype=np.float32))
#     masks.append(X.notna().to_numpy(dtype=np.float32))
#     timestamps.append(X.index.to_numpy(dtype=np.float32))

#     labels.append(outcomes.loc[patient_id, "In-hospital_death"])
#     patient_ids.append(patient_id)

# lengths = np.array([len(x) for x in sequences])
# N, D = len(sequences), len(FEATURES)
# max_T = lengths.max()

# X = np.full((N, max_T, D), np.nan, dtype=np.float32)
# M = np.zeros((N, max_T, D), dtype=np.float32)
# T = np.full((N, max_T), np.nan, dtype=np.float32)

# for i, (x, m, t) in enumerate(zip(sequences, masks, timestamps)):
#     n = len(x)
#     X[i, :n] = x
#     M[i, :n] = m
#     T[i, :n] = t

# y = np.asarray(labels, dtype=np.int64)
# patient_ids = np.asarray(patient_ids)

# patient_missing = np.stack([1 - m.mean(axis=0) for m in masks])
# missing_rates = patient_missing.mean(axis=0)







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
    los_less_than_three = outcomes.loc[patient_id, "Length_of_stay"] < 3
    saps_i = outcomes.loc[patient_id, "SAPS-I"]
    sofa = outcomes.loc[patient_id, "SOFA"]

    mortality_task.append(in_hostpital_mortality)
    all_tasks.append([in_hostpital_mortality, los_less_than_three, saps_i, sofa])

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

mortality_task = torch.tensor(mortality_task, dtype=torch.float32)

dataset = {
    "X": X,
    "M": M,
    "Delta": Delta,
    "mortality_task": mortality_task,
}

torch.save(dataset, "./physionet_2012/physionet_filtered.pt")
