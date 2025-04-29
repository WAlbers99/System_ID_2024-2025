import pandas as pd

class DataPreProccesser:
    def clean_data_crude(data):
        
        return data[data['Cm'] < 0]
    
    def find_good_segments(data: pd.DataFrame):
        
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
    
    def break_up_dataset(self, data: pd.DataFrame):
        
        #get good sections
        good_section = self.find_good_segments(data)
        
        #TODO: also make a different function with the below
        # The good data parts are split up in parts which are very similar
        # therefore, make splits for training set and validation set in each good data part 
        # to cover all conditions in both sets
        
        validation_set 
        
        
        #split dataset in good sections
        datasets = [ data[index] for index in good_section]
        
        
        
        
        return datasets