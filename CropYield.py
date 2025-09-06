'''from tkinter import messagebox
from tkinter import *
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog
import tkinter
import numpy as np
from tkinter import filedialog
import pandas as pd 
from sklearn.model_selection import train_test_split 
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor



main = tkinter.Tk()
main.title("Crop Yield Prediction using Machine Learning Algorithm")
main.geometry("1300x1200")


global filename
global X_train, X_test, y_train, y_test
global X,Y
global dataset
global le
global model

def upload():
    global filename
    global dataset
    text.delete('1.0', END)
    filename = filedialog.askopenfilename(initialdir = "Dataset")
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,'Tweets dataset loaded\n')
    dataset = pd.read_csv(filename)
    dataset.fillna(0, inplace = True)
    dataset['Production'] = dataset['Production'].astype(np.int64)
    text.insert(END,str(dataset.head())+"\n")

def processDataset():
    global le
    global dataset
    global X_train, X_test, y_train, y_test
    global X,Y
    text.delete('1.0', END)
    le = LabelEncoder()

    dataset['State_Name'] = pd.Series(le.fit_transform(dataset['State_Name']))
    dataset['District_Name'] = pd.Series(le.fit_transform(dataset['District_Name']))
    dataset['Season'] = pd.Series(le.fit_transform(dataset['Season']))
    dataset['Crop'] = pd.Series(le.fit_transform(dataset['Crop']))
    text.insert(END,str(dataset.head())+"\n")
    datasets = dataset.values
    cols = datasets.shape[1]-1
    X = datasets[:,0:cols]
    Y = datasets[:,cols]
    Y = Y.astype('uint8')
    X = normalize(X)
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
    text.insert(END,"\n\nTotal records found in dataset is : "+str(len(X))+"\n")
    text.insert(END,"80% records used to train machine learning algorithm : "+str(X_train.shape[0])+"\n")
    text.insert(END,"20% records used to train machine learning algorithm : "+str(X_test.shape[0])+"\n")


def trainModel():
    global model
    text.delete('1.0', END)
    global X_train, X_test, y_train, y_test
    global X,Y

    model = DecisionTreeRegressor(max_depth=100,random_state=0,max_leaf_nodes=20,max_features=5,splitter="random")
    model.fit(X,Y)
    predict = model.predict(X_test)
    mse = mean_squared_error(predict,y_test)
    rmse = np.sqrt(mse)/ 1000
    text.insert(END,"Training process completed\n")
    text.insert(END,"Decision Tree Machine Learning Algorithm Training RMSE Error Rate : "+str(rmse)+"\n\n")


def cropYieldPredict():
    global model
    global le
    text.delete('1.0', END)
    testname = filedialog.askopenfilename(initialdir = "Dataset")
    test = pd.read_csv(testname)
    test.fillna(0, inplace = True)
    test['State_Name'] = pd.Series(le.fit_transform(test['State_Name']))
    test['District_Name'] = pd.Series(le.fit_transform(test['District_Name']))
    test['Season'] = pd.Series(le.fit_transform(test['Season']))
    test['Crop'] = pd.Series(le.fit_transform(test['Crop']))
    test = test.values
    test = normalize(test)
    cols = test.shape[1]
    test = test[:,0:cols]
    predict = model.predict(test)
    for i in range(len(predict)):
        production = predict[i] * 100
        crop_yield = (production / 10000) / 10
        text.insert(END,"Test Record : "+str(test[i])+" Production would be : "+str(production)+" KGs\n")
        text.insert(END,"Yield would be : "+str(crop_yield)+" KGs/acre\n\n")
    

def close():
    main.destroy()

font = ('times', 16, 'bold')
title = Label(main, text='Crop Yield Prediction using Machine Learning Algorithm')
title.config(bg='dark goldenrod', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 14, 'bold')
upload = Button(main, text="Upload Crop Dataset", command=upload)
upload.place(x=700,y=100)
upload.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='DarkOrange1', fg='white')  
pathlabel.config(font=font1)           
#pathlabel.place(x=700,y=100)

processButton = Button(main, text="Preprocess Dataset", command=processDataset)
processButton.place(x=700,y=150)
processButton.config(font=font1) 

mlButton = Button(main, text="Train Machine Learning Algorithm", command=trainModel)
mlButton.place(x=700,y=200)
mlButton.config(font=font1) 

predictButton = Button(main, text="Upload Test Data & Predict Yield", command=cropYieldPredict)
predictButton.place(x=700,y=250)
predictButton.config(font=font1)

closeButton = Button(main, text="Close", command=close)
closeButton.place(x=700,y=300)
closeButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=30,width=80)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10,y=100)
text.config(font=font1)


main.config(bg='turquoise')
main.mainloop()'''

'''from tkinter import messagebox
from tkinter import *
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog
import tkinter
import numpy as np
from tkinter import filedialog
import pandas as pd 
from sklearn.model_selection import train_test_split 
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns

main = tkinter.Tk()
main.title("Crop Yield Prediction using Machine Learning Algorithm")
main.geometry("1500x1200")

global filename
global X_train, X_test, y_train, y_test
global X, Y
global dataset
global le
global model
global scaler

# Debug function to check variable states
def debug_status():
    print("\nDEBUG STATUS:")
    print(f"Filename: {filename if 'filename' in globals() else 'Not set'}")
    print(f"Dataset loaded: {not dataset.empty if 'dataset' in globals() else False}")
    print(f"Model trained: {'model' in globals()}")
    if 'X_train' in globals():
        print(f"Training data shape: {X_train.shape}")
        print(f"Test data shape: {X_test.shape}")

def upload():
    global filename
    global dataset
    text.delete('1.0', END)
    try:
        filename = filedialog.askopenfilename(initialdir="Dataset", 
                                           title="Select file",
                                           filetypes=(("CSV files", "*.csv"), 
                                                    ("All files", "*.*")))
        if not filename:  # User cancelled
            text.insert(END, "File selection cancelled\n")
            return
            
        pathlabel.config(text=filename)
        dataset = pd.read_csv(filename)
        
        # Basic data validation
        if 'Production' not in dataset.columns:
            text.insert(END, "Error: Dataset must contain 'Production' column\n")
            return
            
        dataset.fillna(0, inplace=True)
        try:
            dataset['Production'] = dataset['Production'].astype(np.int64)
        except:
            text.insert(END, "Error: Could not convert Production to integer\n")
            return
            
        text.insert(END, 'Dataset loaded successfully\n')
        text.insert(END, f"Dataset shape: {dataset.shape}\n")
        text.insert(END, "First 5 rows:\n")
        text.insert(END, str(dataset.head()) + "\n")
        
        # Enable process button
        processButton.config(state=NORMAL)
        
    except Exception as e:
        text.insert(END, f"Error loading file: {str(e)}\n")
    finally:
        debug_status()

def processDataset():
    global le
    global dataset
    global X_train, X_test, y_train, y_test
    global X, Y
    global scaler
    
    text.delete('1.0', END)
    try:
        if 'dataset' not in globals() or dataset.empty:
            text.insert(END, "Error: No dataset loaded\n")
            return
            
        le = LabelEncoder()
        scaler = StandardScaler()
        
        # Convert categorical columns
        cat_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
        for col in cat_cols:
            if col in dataset.columns:
                dataset[col] = le.fit_transform(dataset[col])
            else:
                text.insert(END, f"Warning: Column {col} not found in dataset\n")
        
        # Separate features and target
        X = dataset.drop('Production', axis=1)
        Y = dataset['Production']
        
        # Normalize features
        X = scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        text.insert(END, "Dataset processed successfully\n")
        text.insert(END, f"\nTotal samples: {len(X)}\n")
        text.insert(END, f"Training samples: {X_train.shape[0]}\n")
        text.insert(END, f"Test samples: {X_test.shape[0]}\n")
        text.insert(END, f"Number of features: {X_train.shape[1]}\n")
        
        # Enable train button
        mlButton.config(state=NORMAL)
        
    except Exception as e:
        text.insert(END, f"Error processing dataset: {str(e)}\n")
    finally:
        debug_status()

def trainModel():
    global model
    text.delete('1.0', END)
    try:
        if 'X_train' not in globals():
            text.insert(END, "Error: Process dataset first\n")
            return

        # Verify data shapes
        text.insert(END, f"X_train shape: {X_train.shape}\n")
        text.insert(END, f"y_train shape: {y_train.shape}\n")
        text.insert(END, f"Data types - X: {X_train.dtype}, y: {y_train.dtype}\n")

        # Check for NaN/inf values
        text.insert(END, f"NaN in X: {np.isnan(X_train).sum()}, y: {np.isnan(y_train).sum()}\n")
        text.insert(END, f"Inf in X: {np.isinf(X_train).sum()}, y: {np.isinf(y_train).sum()}\n")

        # Initialize simpler model first for debugging
        model = RandomForestRegressor(
            n_estimators=50,  # Reduced for faster debugging
            max_depth=10,
            random_state=42,
            verbose=1,  # Add verbosity
            n_jobs=-1  # Use all cores
        )

        text.insert(END, "Starting training...\n")
        main.update()  # Force GUI update to show message

        # Train with progress feedback
        model.fit(X_train, y_train)
        text.insert(END, "Training completed!\n")

        # Evaluate
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        text.insert(END, "\nModel Evaluation:\n")
        text.insert(END, f"RMSE: {rmse:.2f}\n")
        text.insert(END, f"R² Score: {r2:.2f}\n")

        # Enable predict button
        predictButton.config(state=NORMAL)

        # Plot feature importance
        plot_feature_importance(model, dataset.drop('Production', axis=1).columns)

    except Exception as e:
        text.insert(END, f"\nERROR during training: {str(e)}\n")
        # Print full traceback to console
        import traceback
        traceback.print_exc()
    finally:
        debug_status()
def plot_feature_importance(model, feature_names):
    try:
        importance = model.feature_importances_
        indices = np.argsort(importance)[-10:]  # Top 10 features
        
        plt.figure(figsize=(10, 6))
        plt.title("Feature Importance")
        plt.barh(range(len(indices)), importance[indices], color='b', align='center')
        plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
        plt.xlabel("Relative Importance")
        
        # Embed plot in Tkinter window
        canvas = FigureCanvasTkAgg(plt.gcf(), master=main)
        canvas.draw()
        canvas.get_tk_widget().place(x=900, y=400, width=500, height=300)
        
    except Exception as e:
        text.insert(END, f"Error plotting feature importance: {str(e)}\n")

def cropYieldPredict():
    global model, le, scaler, dataset
    text.delete('1.0', END)
    try:
        if 'model' not in globals():
            text.insert(END, "Error: Train model first\n")
            return
            
        testname = filedialog.askopenfilename(initialdir="Dataset",
                                           title="Select test file",
                                           filetypes=(("CSV files", "*.csv"),
                                                    ("All files", "*.*")))
        if not testname:
            text.insert(END, "Test file selection cancelled\n")
            return
            
        # Load and keep original test data for display
        test_original = pd.read_csv(testname)
        test = test_original.copy()
        test.fillna(0, inplace=True)
        
        # Get original training categories
        train_categories = {
            'State_Name': list(dataset['State_Name'].unique()),
            'District_Name': list(dataset['District_Name'].unique()),
            'Season': list(dataset['Season'].unique()),
            'Crop': list(dataset['Crop'].unique())
        }
        
        # Handle unseen categories
        cat_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
        for col in cat_cols:
            if col in test.columns:
                # Replace unseen categories with most frequent
                most_frequent = dataset[col].mode()[0]
                test[col] = test[col].apply(lambda x: x if x in train_categories[col] else most_frequent)
                
                # Transform using the encoder fitted on training data
                le = LabelEncoder()
                le.fit(dataset[col])
                test[col] = le.transform(test[col])
            else:
                test[col] = 0
                
        # Ensure same columns as training
        X_train_cols = dataset.drop('Production', axis=1).columns
        for col in X_train_cols:
            if col not in test.columns:
                test[col] = 0
                
        test = test[X_train_cols]
        test = scaler.transform(test)
        
        # Make predictions
        predictions = model.predict(test)
        
        # Display results in readable format
        text.insert(END, "Prediction Results:\n")
        text.insert(END, "="*50 + "\n")
        text.insert(END, f"{'Crop':<20} {'State':<20} {'District':<20} {'Predicted Production':<20}\n")
        text.insert(END, "-"*50 + "\n")
        
        for i in range(len(predictions)):
            crop = test_original.loc[i, 'Crop'] if 'Crop' in test_original.columns else 'Unknown'
            state = test_original.loc[i, 'State_Name'] if 'State_Name' in test_original.columns else 'Unknown'
            district = test_original.loc[i, 'District_Name'] if 'District_Name' in test_original.columns else 'Unknown'
            production = predictions[i]
            
            text.insert(END, f"{crop:<20} {state:<20} {district:<20} {production:>20.2f} KGs\n")
        
        text.insert(END, "="*50 + "\n")
        text.insert(END, f"\nTotal predictions made: {len(predictions)}\n")
            
        # Plot actual vs predicted if available
        if 'Production' in test_original.columns:
            plot_actual_vs_predicted(test_original['Production'], predictions)
            
    except Exception as e:
        text.insert(END, f"Error during prediction: {str(e)}\n")
        import traceback
        traceback.print_exc()
def plot_actual_vs_predicted(actual, predicted):
    try:
        plt.figure(figsize=(8, 6))
        plt.scatter(actual, predicted, alpha=0.5)
        plt.plot([min(actual), max(actual)], [min(actual), max(actual)], 'k--')
        plt.xlabel("Actual Production")
        plt.ylabel("Predicted Production")
        plt.title("Actual vs Predicted Production")
        
        canvas = FigureCanvasTkAgg(plt.gcf(), master=main)
        canvas.draw()
        canvas.get_tk_widget().place(x=900, y=100, width=500, height=300)
        
    except Exception as e:
        text.insert(END, f"Error plotting results: {str(e)}\n")

# GUI Setup
font = ('times', 16, 'bold')
title = Label(main, text='Crop Yield Prediction using Machine Learning Algorithm')
title.config(bg='dark goldenrod', fg='white')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0, y=5)

font1 = ('times', 14, 'bold')

# Buttons
upload = Button(main, text="Upload Crop Dataset", command=upload)
upload.place(x=50, y=100)
upload.config(font=font1)

pathlabel = Label(main, text="No file selected", bg='DarkOrange1', fg='white')
pathlabel.config(font=font1)
pathlabel.place(x=250, y=105)

processButton = Button(main, text="Preprocess Dataset", command=processDataset, state=DISABLED)
processButton.place(x=50, y=150)
processButton.config(font=font1)

mlButton = Button(main, text="Train Machine Learning Model", command=trainModel, state=DISABLED)
mlButton.place(x=50, y=200)
mlButton.config(font=font1)

predictButton = Button(main, text="Predict Yield", command=cropYieldPredict, state=DISABLED)
predictButton.place(x=50, y=250)
predictButton.config(font=font1)

closeButton = Button(main, text="Close", command=main.destroy)
closeButton.place(x=50, y=300)
closeButton.config(font=font1)

# Text output area
text = Text(main, height=30, width=80, wrap=WORD)
scroll = Scrollbar(main, command=text.yview)
text.configure(yscrollcommand=scroll.set)
text.place(x=50, y=350)
scroll.place(x=830, y=350, height=480)

text.config(font=('times', 12))

main.config(bg='turquoise')
main.mainloop()'''
'''
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import pandas as pd
import numpy as np
import os
from joblib import load
import matplotlib.pyplot as plt

# ---------------- GUI START ---------------- #

class CropYieldApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crop Yield Prediction using Machine Learning")
        self.root.geometry("1000x650")
        self.root.configure(bg="#f0f4f7")  # Light background

        self.dataset_path = ""
        self.test_path = ""
        self.models = None
        self.scaler = None
        self.X_columns = None
        self.predictions = []

        self.create_widgets()

    def create_widgets(self):
        # Title
        title = tk.Label(self.root, text="Crop Yield Prediction using Machine Learning", 
                         font=("Arial", 18, "bold"), bg="#a67c00", fg="white", pady=10)
        title.pack(fill=tk.X)

        # Button Frame
        btn_frame = tk.Frame(self.root, bg="#f0f4f7")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Upload Crop Dataset", command=self.upload_dataset, width=25).grid(row=0, column=0, padx=5, pady=5)
        tk.Button(btn_frame, text="Preprocess Dataset", command=self.preprocess_data, width=25).grid(row=0, column=1, padx=5, pady=5)
        tk.Button(btn_frame, text="Train Machine Learning Model", command=self.train_model, width=25).grid(row=1, column=0, padx=5, pady=5)
        tk.Button(btn_frame, text="Predict Yield", command=self.predict_yield, width=25).grid(row=1, column=1, padx=5, pady=5)
        tk.Button(btn_frame, text="Close", command=self.root.destroy, width=25).grid(row=2, column=0, columnspan=2, pady=5)

        # Prediction Table
        self.tree = ttk.Treeview(self.root, columns=("Crop", "State", "District", "Predicted Production"), show="headings", height=10)
        for col in self.tree["columns"]:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=200)
        self.tree.pack(pady=10)

        # Feature Importance Image
        self.image_label = tk.Label(self.root, bg="#f0f4f7")
        self.image_label.pack(pady=10)

    def upload_dataset(self):
        self.dataset_path = filedialog.askopenfilename(title="Select Crop Dataset", filetypes=[("CSV Files", "*.csv")])
        if self.dataset_path:
            messagebox.showinfo("Dataset Uploaded", "Dataset uploaded successfully!")

    def preprocess_data(self):
        if not self.dataset_path:
            messagebox.showerror("Error", "Please upload a dataset first.")
            return

        df = pd.read_csv(self.dataset_path)
        df.fillna(0, inplace=True)
        df['Production'] = df['Production'].astype(np.int64)

        X = df.drop('Production', axis=1)
        y = df['Production']
        X = pd.get_dummies(X, columns=['State_Name', 'District_Name', 'Season', 'Crop'], drop_first=True)

        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler()
        self.X_columns = X.columns
        self.X_scaled = self.scaler.fit_transform(X)
        self.y = y

        messagebox.showinfo("Preprocessing Complete", "Dataset preprocessing done!")

    def train_model(self):
        if self.X_columns is None:
            messagebox.showerror("Error", "Please preprocess the data first.")
            return

        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_squared_error, r2_score

        X_train, X_test, y_train, y_test = train_test_split(self.X_scaled, self.y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)

        # Save Feature Importance Plot
        importances = model.feature_importances_
        indices = np.argsort(importances)[-6:]
        plt.figure(figsize=(8, 5))
        plt.title("Feature Importance")
        plt.barh(range(len(indices)), importances[indices], color="blue")
        plt.yticks(range(len(indices)), [self.X_columns[i] for i in indices])
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()

        # Load image to GUI
        image = Image.open("feature_importance.png")
        image = image.resize((400, 250))
        img = ImageTk.PhotoImage(image)
        self.image_label.config(image=img)
        self.image_label.image = img

        self.models = {'Random Forest': model}
        messagebox.showinfo("Model Trained", f"Model trained successfully with R2 Score: {r2:.2f}")

    def predict_yield(self):
        if self.models is None:
            messagebox.showerror("Error", "Train the model first.")
            return

        test_path = filedialog.askopenfilename(title="Select Test Dataset", filetypes=[("CSV Files", "*.csv")])
        if not test_path:
            return

        test_df = pd.read_csv(test_path)
        test_df.fillna(0, inplace=True)
        orig_cols = test_df[['Crop', 'State_Name', 'District_Name']]

        test_df = pd.get_dummies(test_df, columns=['State_Name', 'District_Name', 'Season', 'Crop'], drop_first=True)
        for col in self.X_columns:
            if col not in test_df.columns:
                test_df[col] = 0
        test_df = test_df[self.X_columns]

        test_scaled = self.scaler.transform(test_df)
        predictions = self.models['Random Forest'].predict(test_scaled)

        # Clear table
        for i in self.tree.get_children():
            self.tree.delete(i)

        # Insert into table
        for i in range(len(predictions)):
            crop = orig_cols.iloc[i]['Crop']
            state = orig_cols.iloc[i]['State_Name']
            district = orig_cols.iloc[i]['District_Name']
            pred = f"{predictions[i]:.2f} KGs"
            self.tree.insert('', 'end', values=(crop, state, district, pred))


# ---------------- RUN APP ---------------- #

if __name__ == "__main__":
    root = tk.Tk()
    app = CropYieldApp(root)
    root.mainloop()'''
from tkinter import *
from tkinter import ttk
from tkinter.filedialog import askopenfilename
import tkinter
import numpy as np
from tkinter import filedialog, messagebox
import pandas as pd 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import threading
from queue import Queue

main = tkinter.Tk()
main.title("Crop Yield Prediction using Machine Learning Algorithm")
main.geometry("1300x900")
main.config(bg='#f0f0f0')

global filename, X_train, X_test, y_train, y_test, X, Y, dataset, le, model, scaler
global training_thread, message_queue, training_in_progress

message_queue = Queue()
training_in_progress = False

def debug_status():
    print("\nDEBUG STATUS:")
    print(f"Dataset loaded: {not dataset.empty if 'dataset' in globals() else False}")
    print(f"Model trained: {'model' in globals()}")

def process_messages():
    try:
        while True:
            msg = message_queue.get_nowait()
            if msg == "training_complete":
                training_complete()
            elif isinstance(msg, str) and msg.startswith("error:"):
                error = msg[6:]
                text.insert(END, f"\nERROR: {error}\n")
                messagebox.showerror("Error", error)
    except:
        pass
    main.after(100, process_messages)

def upload():
    global filename, dataset
    text.delete('1.0', END)
    try:
        filename = filedialog.askopenfilename(initialdir="Dataset", 
                                           filetypes=(("CSV files", "*.csv"), 
                                                    ("All files", "*.*")))
        if not filename:
            text.insert(END, "File selection cancelled\n")
            return
            
        dataset = pd.read_csv(filename)
        
        if 'Production' not in dataset.columns:
            text.insert(END, "Error: Dataset must contain 'Production' column\n")
            return
            
        dataset.fillna(0, inplace=True)
        try:
            dataset['Production'] = dataset['Production'].astype(np.int64)
        except:
            text.insert(END, "Error: Could not convert Production to integer\n")
            return
            
        text.insert(END, 'Dataset loaded successfully\n')
        text.insert(END, f"Dataset shape: {dataset.shape}\n")
        text.insert(END, "First 5 rows:\n")
        text.insert(END, str(dataset.head()) + "\n")
        
        processButton.config(state=NORMAL)
        
    except Exception as e:
        text.insert(END, f"Error loading file: {str(e)}\n")
    finally:
        debug_status()

def processDataset():
    global le, dataset, X_train, X_test, y_train, y_test, X, Y, scaler
    
    text.delete('1.0', END)
    try:
        if 'dataset' not in globals() or dataset.empty:
            text.insert(END, "Error: No dataset loaded\n")
            return
            
        le = LabelEncoder()
        scaler = StandardScaler()
        
        cat_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
        for col in cat_cols:
            if col in dataset.columns:
                dataset[col] = le.fit_transform(dataset[col])
        
        X = dataset.drop('Production', axis=1)
        Y = dataset['Production']
        
        X = scaler.fit_transform(X)
        
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        text.insert(END, "Dataset processed successfully\n")
        text.insert(END, f"\nTotal samples: {len(X)}\n")
        text.insert(END, f"Training samples: {X_train.shape[0]}\n")
        text.insert(END, f"Test samples: {X_test.shape[0]}\n")
        
        mlButton.config(state=NORMAL)
        
    except Exception as e:
        text.insert(END, f"Error processing dataset: {str(e)}\n")
    finally:
        debug_status()

def train_model_thread():
    global model, training_in_progress
    try:
        model = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        if not training_in_progress:
            return
            
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        message_queue.put("training_complete")
        
    except Exception as e:
        message_queue.put(f"error:{str(e)}")
    finally:
        training_in_progress = False

def start_training():
    global training_thread, training_in_progress
    if 'X_train' not in globals():
        text.insert(END, "Error: Process dataset first\n")
        return

    text.delete('1.0', END)
    text.insert(END, "Started training...\n")
    main.update()
    
    training_in_progress = True
    mlButton.config(state=DISABLED)
    predictButton.config(state=DISABLED)
    processButton.config(state=DISABLED)
    
    training_thread = threading.Thread(target=train_model_thread, daemon=True)
    training_thread.start()

def training_complete():
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    text.insert(END, "Training completed!\n")
    text.insert(END, "\nModel Evaluation:\n")
    text.insert(END, f"RMSE: {rmse:.2f}\n")
    text.insert(END, f"R² Score: {r2:.2f}\n")

    predictButton.config(state=NORMAL)
    mlButton.config(state=NORMAL)
    processButton.config(state=NORMAL)

def cropYieldPredict():
    global model, le, scaler, dataset
    text.delete('1.0', END)
    try:
        if 'model' not in globals():
            text.insert(END, "Error: Train model first\n")
            return
            
        testname = filedialog.askopenfilename(initialdir="Dataset",
                                           filetypes=(("CSV files", "*.csv"),
                                                    ("All files", "*.*")))
        if not testname:
            text.insert(END, "Test file selection cancelled\n")
            return
            
        test_original = pd.read_csv(testname)
        test = test_original.copy()
        test.fillna(0, inplace=True)
        
        for i in tree.get_children():
            tree.delete(i)
            
        cat_cols = ['State_Name', 'District_Name', 'Season', 'Crop']
        for col in cat_cols:
            if col in test.columns:
                most_frequent = dataset[col].mode()[0]
                valid_values = set(dataset[col].unique())
                test[col] = test[col].apply(lambda x: x if x in valid_values else most_frequent)
                le = LabelEncoder()
                le.fit(dataset[col])
                test[col] = le.transform(test[col])
            else:
                test[col] = 0
                
        X_train_cols = dataset.drop('Production', axis=1).columns
        for col in X_train_cols:
            if col not in test.columns:
                test[col] = 0
                
        test = test[X_train_cols]
        test = scaler.transform(test)
        
        predictions = model.predict(test)
        
        for i in range(len(predictions)):
            crop = test_original.loc[i, 'Crop'] if 'Crop' in test_original.columns else 'Unknown'
            state = test_original.loc[i, 'State_Name'] if 'State_Name' in test_original.columns else 'Unknown'
            district = test_original.loc[i, 'District_Name'] if 'District_Name' in test_original.columns else 'Unknown'
            production = f"{predictions[i]:.2f} KGs"
            
            tree.insert("", "end", values=(crop, state, district, production))
        
        text.insert(END, f"Successfully generated {len(predictions)} predictions\n")
            
    except Exception as e:
        text.insert(END, f"Error during prediction: {str(e)}\n")

# GUI Setup
title = Label(main, text='Crop Yield Prediction using Machine Learning Algorithm',
             bg='#4682b4', fg='white', font=('times', 16, 'bold'),
             height=3, width=120)
title.place(x=0, y=5)

button_frame = Frame(main, bg='#f0f0f0')
button_frame.place(x=50, y=100, width=800, height=200)

button_style = {'font': ('times', 14, 'bold'), 'width': 25, 'bg': '#e0e0e0'}

upload = Button(button_frame, text="Upload Crop Dataset", command=upload, **button_style)
upload.grid(row=0, column=0, padx=10, pady=10)

processButton = Button(button_frame, text="Preprocess Dataset", command=processDataset, 
                     state=DISABLED, **button_style)
processButton.grid(row=0, column=1, padx=10, pady=10)

mlButton = Button(button_frame, text="Train Model", command=start_training,
                state=DISABLED, **button_style)
mlButton.grid(row=1, column=0, padx=10, pady=10)

predictButton = Button(button_frame, text="Predict Yield", command=cropYieldPredict,
                     state=DISABLED, **button_style)
predictButton.grid(row=1, column=1, padx=10, pady=10)

results_frame = Frame(main, bg='#f0f0f0')
results_frame.place(x=50, y=300, width=1200, height=550)

# Enable resizing of text and treeview
results_frame.grid_rowconfigure(0, weight=1)
results_frame.grid_rowconfigure(1, weight=1)
results_frame.grid_columnconfigure(0, weight=1)

text = Text(results_frame, height=12, width=70, wrap=WORD, font=('times', 12), bg='white')
text.grid(row=0, column=0, padx=10, pady=10, sticky='nsew')

scroll_text = Scrollbar(results_frame, command=text.yview)
scroll_text.grid(row=0, column=1, sticky='ns')
text.config(yscrollcommand=scroll_text.set)

tree_frame = Frame(results_frame, bg='#f0f0f0')
tree_frame.grid(row=1, column=0, columnspan=2, padx=10, pady=10, sticky='nsew')

tree = ttk.Treeview(tree_frame, columns=("Crop", "State", "District", "Prediction"), 
                   show="headings", height=20)
tree.pack(side=LEFT, fill=BOTH, expand=True)

tree.heading("Crop", text="Crop", anchor='center')
tree.heading("State", text="State", anchor='center')
tree.heading("District", text="District", anchor='center')
tree.heading("Prediction", text="Predicted Yield (KGs)", anchor='center')

tree.column("Crop", width=200, anchor='center')
tree.column("State", width=200, anchor='center')
tree.column("District", width=200, anchor='center')
tree.column("Prediction", width=200, anchor='center')

style = ttk.Style()
style.configure("Treeview", font=('times', 11), rowheight=25, background='white', fieldbackground='white')
style.configure("Treeview.Heading", font=('times', 12, 'bold'))

scroll_tree = Scrollbar(tree_frame, orient=VERTICAL, command=tree.yview)
scroll_tree.pack(side=RIGHT, fill=Y)
tree.config(yscrollcommand=scroll_tree.set)

main.after(100, process_messages)
main.mainloop()
