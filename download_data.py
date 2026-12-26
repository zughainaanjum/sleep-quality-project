import glob
import shutil

import kagglehub

# download from Kaggle and copy the csv here
folder = kagglehub.dataset_download("uom190346a/sleep-health-and-lifestyle-dataset")
shutil.copy(glob.glob(folder + "/*.csv")[0], "sleep_data.csv")
print("saved sleep_data.csv")
