import pandas as pd
import numpy as np
import os
class DataProccesser:
    
    def __init__(self, results_location):
        self.results_location = results_location
       
    def pre_process(self,data, start_index = 0,training_percentage = 0.8):
        
        #ignore some time at the start
        data = data.iloc[start_index:,:]
        
        #remove the glitched data       
        clean_data = self.clean_data_crude(data)
        clean_data.reset_index(drop = True, inplace = True)
        
        #return a trainingset and a testing set
        return self.break_up_dataset(clean_data,training_percentage)[:]
        
    
    def clean_data_crude(self,data: pd.DataFrame):
        return data[data['Cm'] < 0]
    
    def find_good_segments(self,data: pd.DataFrame):
        
        # Get the indices where the data is corrupted (e.g., column value > 0)
        corrupted_data_index = pd.Series(data[data['Cm'] > 0].index)

        good_segments = [[0,corrupted_data_index[0]-1]]
        prev_values = corrupted_data_index[0]
        
        #find all the discontinuities in the data
        for corrupted_index in corrupted_data_index.iloc[1:]:
            
            #if indices are sequential update prevrious and continue
            if corrupted_index - prev_values == 1:
                prev_values = corrupted_index
                continue
            
            #error handling
            if corrupted_index - prev_values < 1:
                raise(ValueError("Indices are not ordered "))
            
            #discontinuity in the array -> different part of the corrupted data
            if corrupted_index - prev_values > 1:
                
                #segment found -> update total segment list with it
                good_segments.append([prev_values+1,corrupted_index-1])
                prev_values = corrupted_index
                
        #Last segment will not be found if the data ends with good data
        if corrupted_data_index.iloc[-1]+1 < data.iloc[-1].name:        
            good_segments.append([corrupted_data_index.iloc[-1]+1,data.iloc[-1].name])
        
        return good_segments
    
    def break_up_dataset(self, data: pd.DataFrame,training_percentage):
        
        #train_data = data.iloc[1::2]   # Odd indices: 1, 3, 5, ...
        #val_data = data.iloc[0::2]     # Even indices: 0, 2, 4, ...
        
        N_splits = 6
        N_samples_per_split = int(np.ceil(data.shape[0]/N_splits))
        
        train_mask = np.tile(
            np.r_[np.ones(N_samples_per_split), np.zeros(N_samples_per_split)],
            reps=N_splits // 2)[:data.shape[0]]
        
        # train_data = data.loc[train_mask==1]
        # val_data = data.loc[train_mask==0]
       
        
        train_data = data.sample(frac=training_percentage, random_state=3)
        val_data = data.drop(train_data.index)
        
        return train_data, val_data
    
    def store_parameters(self, theta: np.ndarray, cov:np.ndarray, model_order:int):
        
        directory_path = self.get_storage_location(model_order)
            
        #store parameters
        np.savetxt(os.path.join(directory_path,"theta.csv"),theta,delimiter=",")
        np.savetxt(os.path.join(directory_path,"covariance.csv"),cov,delimiter=",")
    
    def store_parameters_spline(self, theta: np.ndarray, cov:np.ndarray, model_order:int,continuity_order:int):
        
        directory_path = self.get_storage_location_spline(model_order,continuity_order)

        #store parameters
        np.savetxt(os.path.join(directory_path,"theta.csv"),theta,delimiter=",")
        np.savetxt(os.path.join(directory_path,"covariance.csv"),cov,delimiter=",")
            
            
    def get_storage_location(self, model_order:int) -> str:        
        stored_results = os.listdir(self.results_location)
        
        filename = f"modelorder_{model_order}"
        directory_path = os.path.join(self.results_location,filename)

        if filename not in stored_results:
            #make new folder for model order
            os.makedirs(directory_path)
            
        return directory_path
    
    def get_storage_location_spline(self, model_order:int, continuity_order:int) -> str:        
        
        directory_path = self.get_storage_location(model_order)
        stored_results = os.listdir(directory_path)
        
        filename = f"continuityorder_{continuity_order}"
        directory_path = os.path.join(directory_path,filename)

        if filename not in stored_results:
            #make new folder for model order
            os.makedirs(directory_path)
            
        return directory_path

    
    def store_RMSE(self,RMSE_error: float, mean_data: float, model_order: int, type:str ):
        
        directory_path = self.get_storage_location(model_order)
      
        np.savetxt(os.path.join(directory_path,type + ".csv"),
        np.array([RMSE_error, np.abs(RMSE_error / mean_data * 100),mean_data]),delimiter=",")
        
    def store_RMSE_spline(self,RMSE_error: float, mean_data: float, model_order: int, continuity_order:int, type:str ):
        
        directory_path = self.get_storage_location_spline(model_order,continuity_order)
        
        np.savetxt(os.path.join(directory_path,type + ".csv"),
        np.array([RMSE_error, np.abs(RMSE_error / mean_data * 100),mean_data]),delimiter=",")

    def load_results(self, path: str, model_order: int):
        
        directory_path = os.path.join(path, f'modelorder_{model_order}')
        theta = pd.read_csv(os.path.join(directory_path,'theta.csv'))
        covariance = pd.read_csv(os.path.join(directory_path,'covariance.csv'))
        own_validation = np.loadtxt(os.path.join(directory_path,'own_validation.csv'),delimiter=",")
        special_validation = np.loadtxt(os.path.join(directory_path,'special_validation.csv'),delimiter=",")

        return theta, covariance, own_validation, special_validation
    
    