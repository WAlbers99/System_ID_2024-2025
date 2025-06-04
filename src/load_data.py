import pandas as pd
import os

class Loader():
    
    def __init__(self, data_location):
        
        #csv file names
        raw_training_data = 'F16traindata_CMabV_2025.csv'
        validation_data  = 'F16validationdata_2025.csv'
        filtered_data = 'F16traindata_CMab_2025_filtered.csv'
        
        #path to the data
        self.raw_training_data_location =      os.path.join(data_location, raw_training_data)
        self.validation_data_location =        os.path.join(data_location, validation_data)
        self.filtered_training_data_location = os.path.join(data_location, filtered_data)

    def load_validation_data(self):
        header = ['Cm', 'alpha (rad)', 'beta (rad)']
        df = pd.read_csv(self.validation_data_location, names=header)
        return df
    
    def load_raw_training_data(self):
        header = ['Cm','alpha_m (rad)', 'beta_m (rad)', 'V_m (m/s)', "u_dot (m/s^2)", "v_dot (m/s^2)", "w_dot (m/s^2)"]
        return pd.read_csv(self.raw_training_data_location, names=header)
    
    def load_KF_Data(self):
        header = ['Cm', 'alpha (rad)', 'beta (rad)', "v (m/s)"]
        df = pd.read_csv(self.filtered_training_data_location,header= 0)
        
        return df

    def dump_KF_filtered_data(self,data: pd.DataFrame ):
        data.to_csv(self.filtered_training_data_location, index= False)
        
        

        

