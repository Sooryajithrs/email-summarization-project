import streamlit as st
import requests


API_BASE = "http://127.0.0.1:8001"

CLASSIFY_URL = f"{API_BASE}/classify"
HEALTH_URL = f"{API_BASE}/health"


st.set_page_config(
    page_title="Email Classifier",
    page_icon="📧",
    layout="centered"
)


st.title("📧 Email Classifier")
st.caption("Classify emails and generate summary for work emails")
st.divider()


def check_api():
    try:
        response = requests.get(HEALTH_URL, timeout=3)
        if response.status_code == 200:
            data = response.json()
            return data.get("classifier_loaded", False)
        return False
    except:
        return False


if check_api():
    st.success("Backend Connected and Models Loaded")
else:
    st.error("Backend not running or models not loaded")
    st.code("Run:\nuvicorn app:app --host 127.0.0.1 --port 8001")

st.divider()



email_text = st.text_area(
    "Paste Email Content",
    height=200,
    placeholder="Example: Please submit the financial report before Friday..."
)



def classify_email(text):
    try:
        response = requests.post(
            CLASSIFY_URL,
            json={"text": text},
            timeout=15
        )

        if response.status_code == 200:
            return response.json()
        else:
            return {
                "error": f"API Error {response.status_code}",
                "details": response.text
            }

    except requests.exceptions.ConnectionError:
        return {
            "error": "Cannot connect to FastAPI backend",
            "details": "Make sure FastAPI is running"
        }

    except Exception as e:
        return {
            "error": str(e)
        }



if st.button("🔍 Classify Email", use_container_width=True):

    if not email_text.strip():
        st.warning("Please enter email text")

    else:
        with st.spinner("Processing email..."):
            result = classify_email(email_text)

        if "error" in result:
            st.error(result["error"])
            if "details" in result:
                st.code(result["details"])

        else:
            label = result["label"]
            confidence = result["confidence"]
            summary = result["summary"]

            st.subheader("Classification Result")


            if label == "Work":
                st.success("WORK EMAIL")
                box_color = "#e6f4ea"
            else:
                st.info("PERSONAL EMAIL")
                box_color = "#e8f0fe"

            st.write(f"Confidence: **{confidence*100:.2f}%**")

            st.divider()

            st.subheader("Email Summary")

            st.markdown(
            f"""
            <div style="
                background-color:{box_color};
                padding:18px;
                border-radius:10px;
                font-size:15px;
                line-height:1.6;
                white-space:pre-wrap;
                word-wrap:break-word;
                color:#000000;
            ">
            {summary}
            </div>
            """,
            unsafe_allow_html=True
        )   

            with st.expander("Technical Details"):
                st.json(result)


st.divider()
st.caption("FastAPI Backend running on port 8001")