import os
import sys
import streamlit as st

# ------------------------------------------------------------
# PROJECT ROOT
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ------------------------------------------------------------
# LANGGRAPH WORKFLOW
# ------------------------------------------------------------

from src.part3.workflow import build_workflow


# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------

st.set_page_config(
    page_title="Flipkart Order Intelligence",
    page_icon="🛒",
    layout="wide"
)


# ------------------------------------------------------------
# TITLE
# ------------------------------------------------------------

st.title("🛒 Flipkart Order Intelligence")
st.caption(
    "AI-powered return risk prediction, product classification, "
    "and policy assistance"
)


# ------------------------------------------------------------
# LOAD WORKFLOW
# ------------------------------------------------------------

@st.cache_resource
def load_workflow():
    return build_workflow()


app = load_workflow()


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------

st.sidebar.header("System Capabilities")

st.sidebar.markdown(
    """
    **Available features**

    - 📚 Policy / RAG Assistant
    - 📊 Return Risk Prediction
    - 🖼️ Product Image Classification
    - 🛡️ Prompt Injection Protection
    - ✅ Grounded Responses
    """
)


# ------------------------------------------------------------
# TABS
# ------------------------------------------------------------

tab1, tab2, tab3 = st.tabs(
    [
        "📚 Policy Assistant",
        "📊 Return Risk",
        "🖼️ Product Classification"
    ]
)


# ============================================================
# TAB 1 — POLICY ASSISTANT
# ============================================================

with tab1:

    st.header("Policy Assistant")

    query = st.text_input(
        "Ask a question about returns, refunds, delivery, etc.",
        placeholder="How many days do I have to return an apparel product?"
    )

    if st.button(
        "Ask Policy Assistant",
        key="policy_button"
    ):

        if not query.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching policy knowledge base..."):

                result = app.invoke(
                    {
                        "user_query": query,
                        "conversation_history": []
                    }
                )

            st.subheader("Answer")

            st.write(
                result.get(
                    "response",
                    "No response generated."
                )
            )

            groundedness = result.get(
                "groundedness_result"
            )

            if groundedness:

                if groundedness.get("grounded"):

                    st.success(
                        "✅ Response is grounded in the policy knowledge base."
                    )

                else:

                    st.warning(
                        "⚠️ The system could not find sufficient "
                        "supporting policy evidence."
                    )

                with st.expander("Groundedness Details"):

                    st.json(groundedness)


# ============================================================
# TAB 2 — RETURN RISK
# ============================================================

with tab2:

    st.header("Return Risk Prediction")

    col1, col2 = st.columns(2)

    with col1:

        price = st.number_input(
            "Price (₹)",
            min_value=1.0,
            value=1500.0
        )

        discount = st.number_input(
            "Discount (%)",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

        tenure = st.number_input(
            "Customer Tenure (days)",
            min_value=0,
            value=300
        )

        previous_orders = st.number_input(
            "Previous Orders",
            min_value=0,
            value=10
        )

        previous_returns = st.number_input(
            "Previous Returns",
            min_value=0,
            value=1
        )

    with col2:

        distance = st.number_input(
            "Delivery Distance (km)",
            min_value=0.0,
            value=8.0
        )

        delivery_days = st.number_input(
            "Delivery Days",
            min_value=0,
            value=4
        )

        weekend = st.selectbox(
            "Weekend Order?",
            ["No", "Yes"]
        )

        rating = st.number_input(
            "Rating Given",
            min_value=0.0,
            max_value=5.0,
            value=4.0
        )

        category = st.selectbox(
            "Product Category",
            [
                "Apparel",
                "Electronics",
                "Home",
                "Footwear",
                "Beauty"
            ]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "COD",
                "Prepaid_Card",
                "Prepaid_UPI",
                "Wallet"
            ]
        )

    if st.button(
        "Predict Return Risk",
        key="risk_button"
    ):

        order_features = {

            "price_inr": price,

            "discount_pct": discount,

            "customer_tenure_days": tenure,

            "num_previous_orders": previous_orders,

            "num_previous_returns": previous_returns,

            "delivery_distance_km": distance,

            "delivery_days": delivery_days,

            "is_weekend_order":
                1 if weekend == "Yes" else 0,

            "rating_given": rating,

            "product_category": category,

            "payment_method": payment
        }

        with st.spinner("Calculating return risk..."):

            result = app.invoke(
                {
                    "user_query":
                        "What is the return risk for this order?",

                    "order_features":
                        order_features,

                    "conversation_history": []
                }
            )

        st.subheader("Prediction")

        st.info(
            result.get(
                "response",
                "No prediction generated."
            )
        )


# ============================================================
# TAB 3 — IMAGE CLASSIFICATION
# ============================================================
# ============================================================
# TAB 3 — IMAGE CLASSIFICATION
# ============================================================

with tab3:

    st.header("Product Image Classification")

    st.write(
        "Upload a product image to classify it using the "
        "trained ResNet-18 feature extractor."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        key="product_image"
    )

    if uploaded_file is not None:

        from PIL import Image

        try:

            # Read uploaded image
            image = Image.open(uploaded_file)

            # Make sure the image is fully loaded
            image.load()

            st.success(
                f"Image uploaded successfully: "
                f"{uploaded_file.name}"
            )

            # Display image
            st.image(
                image,
                caption=uploaded_file.name,
                width=300
            )

            # ------------------------------------------------
            # Save uploaded image
            # ------------------------------------------------

            upload_directory = os.path.join(
                PROJECT_ROOT,
                "data",
                "sample_images"
            )

            os.makedirs(
                upload_directory,
                exist_ok=True
            )

            temp_path = os.path.join(
                upload_directory,
                "uploaded_product.png"
            )

            # Convert to RGB because the classifier expects
            # a normal image format.
            image = image.convert("RGB")

            image.save(
                temp_path,
                format="PNG"
            )

            st.caption(
                f"Saved temporarily as: {temp_path}"
            )

            # ------------------------------------------------
            # CLASSIFY
            # ------------------------------------------------

            if st.button(
                "🔍 Classify Product",
                key="image_button"
            ):

                with st.spinner(
                    "Classifying product image..."
                ):

                    result = app.invoke(
                        {
                            "user_query":
                                "What product category is shown "
                                "in this image?",

                            "image_path":
                                temp_path,

                            "conversation_history": []
                        }
                    )

                st.subheader("Classification Result")

                response = result.get(
                    "response",
                    "No classification generated."
                )

                st.success(response)

        except Exception as e:

            st.error(
                "Unable to load this image."
            )

            st.exception(e)



# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "Flipkart Order Intelligence — Part 3 AI Agent"
)
