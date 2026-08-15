import streamlit as st
import pickle
import matplotlib.pyplot as plt
from datetime import datetime

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

with open("vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

st.set_page_config(
    page_title="AI Fake News Detector",
    layout="wide"
)

st.title("📰 AI-Powered Fake News Detector")

st.write(
    "Enter a news article below to check whether it is Real or Fake."
)

news = st.text_area(
    "📝 Enter News Article",
    height=250,
    placeholder="Paste your news article here..."
)

if st.button("🔍 Check News"):

    if news.strip() == "":
                st.warning(" Please enter a news article.")

    else:

        news_tfidf = vectorizer.transform([news])

        prediction = model.predict(news_tfidf)[0]

        probabilities = model.predict_proba(
            news_tfidf
        ).flatten()


        fake_confidence = probabilities[0] * 100
        real_confidence = probabilities[1] * 100

        important_words = []

        report_reason = ""

        report_type = ""


        if prediction == 0:

            st.error("❌ FAKE NEWS ❌")

            confidence = fake_confidence

            report_type = "FAKE NEWS"

        else:

            st.success("✅ REAL NEWS ✅")

            confidence = real_confidence

            report_type = "REAL NEWS"


        st.subheader("📊 Prediction Confidence")

        st.write(
            f"**Confidence: {confidence:.2f}%**"
        )


        labels = [
            "Fake News",
            "Real News"
        ]

        values = [
            fake_confidence,
            real_confidence
        ]


        fig, ax = plt.subplots(figsize=(4,3))
        ax.pie(
            values,
            labels=labels,
            autopct="%1.1f%%",
            startangle=90
        )
        ax.set_title(
            "Fake vs Real News Confidence"
        )

        st.pyplot(fig,use_container_width=False)


        feature_names = (
            vectorizer.get_feature_names_out()
        )


        input_values = (
            news_tfidf.toarray()[0]
        )


        coefficients = model.coef_[0]


        contributions = (
            input_values * coefficients
        )


        st.subheader("🔎 Why this prediction?")


        if prediction == 0:

            st.error(
                "❌ The AI predicted this news as Fake."
            )


            st.write(
                "### ❓ Why is it predicted as Fake?"
            )


            report_reason = (
                "The model found language patterns "
                "that are more strongly associated "
                "with Fake News in the training dataset."
            )


            st.write(report_reason)


            st.write(
                f"Fake probability: "
                f"**{fake_confidence:.2f}%**"
            )


            st.write(
                f"Real probability: "
                f"**{real_confidence:.2f}%**"
            )


            important_indices = (
                contributions.argsort()[:10]
            )


            for index in important_indices:

                if input_values[index] > 0:

                    important_words.append(
                        feature_names[index]
                    )


            if important_words:

                st.write(
                    "### 📝 Important Indicators"
                )


                for word in important_words:

                    st.write(
                        f"• **{word}**"
                    )

            st.write(
                "### ✅ What would make this claim trustworthy?"
            )


            st.write(
                "The claim should be supported by a "
                "reliable source such as an official "
                "government website, recognized news "
                "organization, scientific organization, "
                "or another trustworthy primary source."
            )

        else:

            st.success(
                "✅ The AI predicted this news as Real."
            )


            st.write(
                "### ❓ Why is it predicted as Real?"
            )


            report_reason = (
                "The model found language patterns "
                "that are more strongly associated "
                "with Real News in the training dataset."
            )


            st.write(report_reason)


            st.write(
                f"Real probability: "
                f"**{real_confidence:.2f}%**"
            )


            st.write(
                f"Fake probability: "
                f"**{fake_confidence:.2f}%**"
            )

            important_indices = (
                contributions.argsort()[-10:][::-1]
            )


            for index in important_indices:

                if input_values[index] > 0:

                    important_words.append(
                        feature_names[index]
                    )


            if important_words:

                st.write(
                    "### 📝 Important Indicators"
                )


                for word in important_words:

                    st.write(
                        f"• **{word}**"
                    )

            st.write(
                "### ✅ Why is it considered Real?"
            )


            st.write(
                "According to the trained model, "
                "the language and word patterns in "
                "this article are more similar to "
                "Real News examples than Fake News "
                "examples."
            )

        st.info(
            "⚠️ Important: The prediction and "
            "important words are model-based "
            "indicators. They are not absolute proof "
            "that the news is Fake or Real. "
            "Important news should always be "
            "verified using reliable sources."
        )

        st.subheader("📄 Generate Report")


        current_time = datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        )


        report = f"""

Date & Time:
{current_time}

{news}


Result:
{report_type}

Confidence:
{confidence:.2f}%

Fake Probability:
{fake_confidence:.2f}%

Real Probability:
{real_confidence:.2f}%

{report_reason}

"""


        if important_words:

            for word in important_words:

                report += f"- {word}\n"

        else:

            report += (
                "No strong individual indicators found.\n"
            )


        if prediction == 0:

            report += """
----------------------------------------
WHAT WOULD MAKE THIS CLAIM TRUSTWORTHY?
----------------------------------------

The claim should be supported by a reliable
source such as an official government website,
recognized news organization, scientific
organization, or another trustworthy
primary source.

"""

        else:

            report += """
----------------------------------------
WHY IS IT CONSIDERED REAL?
----------------------------------------

According to the trained model, the language
and word patterns are more similar to Real
News examples than Fake News examples.

"""


        report += """
----------------------------------------
DISCLAIMER
----------------------------------------

This is an AI-based prediction.

The result is based on patterns learned
from the training dataset.

It should not be considered absolute proof
that the news is Fake or Real.

Important news should always be verified
using reliable and official sources.

========================================
"""

        st.download_button(
            label="⬇️ Download Report",
            data=report,
            file_name="Fake_News_Report.txt",
            mime="text/plain"
        )