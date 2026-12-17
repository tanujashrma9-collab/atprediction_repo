
import pandas as pd
import streamlit as st
import pickle
import joblib

from sqlalchemy import create_engine, URL


# Load saved models
@st.cache_resource
def load_models():
    impute = joblib.load("atwcusecase")
    winsor = joblib.load("winzor")

    with open("poly_model.pkl", "rb") as f:
        poly_model = pickle.load(f)

    return impute, winsor, poly_model


impute, winsor, poly_model = load_models()


def predict_AT(data, user, pw, db, host):

    connection_url = URL.create(
        drivername="mysql+pymysql",
        username=user,
        password=pw,
        host=host,
        port=3306,
        database=db
    )

    engine = create_engine(connection_url)

    try:
        numeric_data = data.select_dtypes(
            exclude=["object"]
        )

        clean1 = pd.DataFrame(
            impute.transform(numeric_data),
            columns=numeric_data.columns,
            index=data.index
        )

        clean2 = pd.DataFrame(
            winsor.transform(clean1),
            columns=clean1.columns,
            index=data.index
        )

        prediction = pd.DataFrame(
            poly_model.predict(clean2),
            columns=["Pred_AT"],
            index=data.index
        )

        final = pd.concat([prediction, data], axis=1)

        final.to_sql(
            "mpg_predictions",
            con=engine,
            if_exists="replace",
            chunksize=1000,
            index=False
        )

        return final

    finally:
        engine.dispose()


def main():

    st.title("AT Prediction")
    st.sidebar.title("Fuel Efficiency Prediction")

    st.markdown(
        """
        <div style="background-color:tomato;padding:10px">
        <h2 style="color:white;text-align:center;">
        AT Prediction ML App
        </h2>
        </div>
        """,
        unsafe_allow_html=True
    )

    uploadedFile = st.sidebar.file_uploader(
        "Choose a file",
        type=["csv", "xlsx"]
    )

    data = None

    if uploadedFile is not None:

        try:
            if uploadedFile.name.endswith(".csv"):
                data = pd.read_csv(uploadedFile)
            else:
                data = pd.read_excel(uploadedFile)

            st.write("Uploaded Data")
            st.dataframe(data.head())

        except Exception as e:
            st.error(f"File error: {e}")

    else:
        st.warning("Please upload a CSV or Excel file.")

    st.sidebar.markdown("### Database Credentials")

    host = st.sidebar.text_input(
        "Database Host",
        "localhost"
    )

    user = st.sidebar.text_input("Username")

    pw = st.sidebar.text_input(
        "Password",
        type="password"
    )

    db = st.sidebar.text_input("Database Name")

    if st.button("Predict"):

        if data is None:
            st.error("Please upload a file first.")

        elif not user or not pw or not db or not host:
            st.error("Please enter all database credentials.")

        else:
            try:
                result = predict_AT(
                    data, user, pw, db, host
                )

                st.success("Prediction successful!")

                st.dataframe(result)

            except Exception as e:
                st.error(f"Prediction error: {e}")


if __name__ == "__main__":
    main()
