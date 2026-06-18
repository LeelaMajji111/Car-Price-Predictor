import pandas as pd
import pickle
from flask import Flask,render_template,request
a=Flask(__name__,template_folder="templates")
model=pickle.load(open("LinearRegression.pkl","rb"))
car=pd.read_csv("Cleaned CarData.csv")  #to get all company,fuels names
@a.route('/')
def index():
    companies=sorted(car["company"].unique())   #getting all details from datset and it returns
    car_models=sorted(car["name"].unique())
    year=sorted(car["year"].unique(),reverse=True)
    fuel_type=car["fuel_type"].unique()
    companies.insert(0,"Select Company")
    return render_template("Iindex.html",companies=companies,car_models=car_models,years=year,fuel_types=fuel_type)


@a.route("/predict",methods=["POST"])
def predict():
    car_model=request.form.get("car_model")
    company=request.form.get("company")
    year=int(request.form.get("year"))
    fuel_type=request.form.get("fuel_type")
    kms_driven=int(request.form.get("kilo_driven"))


    prediction=model.predict(pd.DataFrame([[car_model,company,year,kms_driven,fuel_type]],columns=["name","company","year","kms_driven","fuel_type"]))

    return render_template("Iindex.html",prediction_text="Predicted Price:Rs{:.2f}".format(prediction[0]))
if __name__=="__main__":
    a.run(debug=True)