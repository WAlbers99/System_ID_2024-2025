import pandas as pd
import numpy as np
import os
import json
class DataProccesser:
    
    def __init__(self, results_location):
        self.results_location = results_location
       
        if not os.path.exists(self.results_location):
           os.makedirs(self.results_location)
       
           
       
    def pre_process(self,data, training_segments , start_index = 0,training_percentage = 0.5):
        
        #ignore some time at the start
        data = data.iloc[start_index:,:]
        #remove the glitched data       
        clean_data = self.clean_data_crude(data)
        clean_data = self.break_dataset_on_glitches(clean_data)
        clean_data.reset_index(drop = True, inplace = True)
        
        #split up dataset in the training and validation set
        training_set, validation_set = self.split_by_segments(clean_data,training_segments)[:]
        
        n_training_set = training_set.shape[0]
        n_validation_set = validation_set.shape[0]
        n_datapoints =  n_training_set + n_validation_set
        print(f"Training set contains {(n_training_set / n_datapoints * 100):.2f} % of the total data")
        # training set should be at max 50 % of the data
        assert(n_training_set / n_datapoints <training_percentage)
        
        return  training_set, validation_set
        
    

    def break_dataset_on_glitches(self, data: pd.DataFrame):
        # find if the dataset time_index is not sequential which indicates bad data
        time_jumps = np.diff(data.index)
        section = 0
        section_list = [section]
        
        # add the section to a list so that it can be added to the dataframe at the end
        for i in range(len(time_jumps)):
            
            # if time index is not sequential -> new section 
            if time_jumps[i] > 1:
                section +=1
            
            # add the section to the result list  
            section_list.append(section)
        
        # np.diff returns an array that is one smaller 
        # so add one section to match the dimension of the dat
        # section_list.append(section)
        
        data['section'] =  section_list
        data['original_idx'] = data.index
        return data

           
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
    

    def split_by_segments(self, data: pd.DataFrame, train_segments: list):
        """
        Splits the data into training and test sets based on segment indices.
        
        Parameters:
        data (pd.DataFrame): The cleaned data with a 'section' column.
        train_segments (list): List of segment indices to use for the test set.
        
        Returns:
        tuple: (train_data, test_data) where train_data excludes the test segments and test_data includes only the test segments.
        """
        # Ensure 'section' column exists
        if 'section' not in data.columns:
            raise ValueError("Data must have a 'section' column. Run break_dataset_on_glitches first.")
        
        # Split data based on segments
        test_data =  data[~data['section'].isin(train_segments)]
        train_data = data[data['section'].isin(train_segments)]
        
        return train_data, test_data
    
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

    
    def store_RMSE(self,RMSE_error: float, mean_error:float, mean_data: float, model_order: int, settype:str ):
        
        directory_path = self.get_storage_location(model_order)
      
        # np.savetxt(os.path.join(directory_path,settype + ".csv"),
        # np.array([RMSE_error, np.abs(RMSE_error / mean_data * 100),mean_data, mean_error]),delimiter=",")
        
        results = {
            "RMSE_error": float(RMSE_error),
            "RMSE_percentage": float(np.abs(RMSE_error / mean_data * 100)),
            "mean_data": float(mean_data),
            "mean_error": float(mean_error),
            }
        
        file_path = os.path.join(directory_path, f"{settype}.json")

        with open(file_path, "w") as f:
            json.dump(results, f)
        
        
    def store_RMSE_spline(self, RMSE_error: float, mean_error: float, mean_relative_rmse: float, model_order: int, continuity_order: int, type_dataset: str):
        
        directory_path = self.get_storage_location_spline(model_order, continuity_order)
        
        data = {
            "RMSE": RMSE_error,
            "relative_RMSE": mean_relative_rmse,
            "mean_error": mean_error
        }
        
        with open(os.path.join(directory_path, type_dataset + ".json"), 'w') as f:
            json.dump(data, f)

    def load_results(self, path: str, model_order: int):

        directory_path = os.path.join(path, f"modelorder_{model_order}")

        theta = pd.read_csv(os.path.join(directory_path, "theta.csv"), header=None)
        covariance = pd.read_csv(os.path.join(directory_path, "covariance.csv"), header=None)

        # helper function to load json and convert back to old array format
        def load_error_json(filename):
            with open(os.path.join(directory_path, filename), "r") as f:
                data = json.load(f)

            return np.array([
                data["RMSE_error"],
                data["RMSE_percentage"],
                data["mean_data"],
                data["mean_error"]
            ])

        own_validation = load_error_json("own_validation.json")
        special_validation = load_error_json("special_validation.json")
        training_error = load_error_json("training_data.json")

        return theta, covariance, own_validation, special_validation, training_error
    
    def load_results_spline(self, path: str, model_order: int, continuity_order: int):

        directory_path = os.path.join(
            path,
            f"modelorder_{model_order}",
            f"continuityorder_{continuity_order}"
        )

        theta = pd.read_csv(
            os.path.join(directory_path, "theta.csv"),
            header=None
        )

        covariance = pd.read_csv(
            os.path.join(directory_path, "covariance.csv"),
            header=None
        )

        with open(os.path.join(directory_path, "own_validation.json"), "r") as f:
            own_validation = json.load(f)

        with open(os.path.join(directory_path, "special_validation.json"), "r") as f:
            special_validation = json.load(f)

        with open(os.path.join(directory_path, "training.json"), "r") as f:
            training_error = json.load(f)

        return theta, covariance, own_validation, special_validation, training_error