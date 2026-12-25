import os
import re
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from groq import Groq
from dotenv import load_dotenv



load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL = "openai/gpt-oss-120b"

if not API_KEY:
    st.error("GROQ_API_KEY not found in .env file.")
    st.stop()

client = Groq(api_key=API_KEY)




st.set_page_config(
    page_title="Nexora AI Data Analyst",
    page_icon="📊",
    layout="wide"
)



if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "current_file_name" not in st.session_state:
    st.session_state.current_file_name = None

if "question_input" not in st.session_state:
    st.session_state.question_input = ""




st.markdown(
    """
    <style>

    .nexora-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 10px;
        margin-bottom: 20px;
    }

    .nexora-table th,
    .nexora-table td {
        padding: 8px 10px;
        border: 1px solid #cccccc;
        text-align: left;
    }

    .nexora-table th {
        font-weight: 700;
    }

    .question-box {
        padding: 12px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 10px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)



def display_table(data, title=None, index=False):

    if title:
        st.markdown(f"### {title}")

    if isinstance(data, pd.Series):
        data = data.to_frame()

    if isinstance(data, pd.DataFrame):

        html = data.to_html(
            index=index,
            border=0,
            classes="nexora-table",
            escape=False
        )

        st.markdown(
            html,
            unsafe_allow_html=True
        )

    else:
        st.markdown(str(data))



def load_file(uploaded_file):

    file_name = uploaded_file.name.lower()

    try:

        if file_name.endswith(".csv"):
            return pd.read_csv(uploaded_file)

        elif file_name.endswith(".xlsx"):
            return pd.read_excel(uploaded_file)

        elif file_name.endswith(".xls"):
            return pd.read_excel(uploaded_file)

        else:
            return None

    except Exception as e:

        st.error(
            f"Error loading file: {e}"
        )

        return None




def summarize_data(df):

    columns_info = []

    for col in df.columns:

        columns_info.append(
            f"{col}: {df[col].dtype}"
        )

    metadata = "\n".join(columns_info)

    sample = df.head(10).to_string()

    prompt = f"""
You are Nexora AI Data Analyst.

Analyze the following dataset.

Dataset shape:
Rows: {len(df)}
Columns: {len(df.columns)}

Columns and data types:
{metadata}

Sample data:
{sample}

Provide a useful business-oriented data analysis summary.

Include:

1. Dataset overview
2. Important columns
3. Numerical insights
4. Categorical insights
5. Possible patterns
6. Potential data quality issues
7. Useful analysis ideas

Keep the explanation clear and concise.
"""

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI Summary Error: {e}"




def ask_question(df, question):

    columns = list(df.columns)

    prompt = f"""
You are Nexora AI Data Analyst.

The user wants to analyze a pandas DataFrame named df.

USER QUESTION:
{question}

DATAFRAME COLUMNS:
{columns}

DATAFRAME SHAPE:
{df.shape}

SAMPLE DATA:
{df.head(10).to_string()}

IMPORTANT RULES:

1. Return ONLY executable Python code.
2. Do NOT use markdown code fences.
3. Do NOT explain the code.
4. The DataFrame is already available as variable df.
5. Do NOT load another dataset.
6. Do NOT use input().
7. Do NOT use print().
8. Available libraries:
   - pandas as pd
   - matplotlib.pyplot as plt
   - seaborn as sns
   - streamlit as st
9. Use exact column names from the dataset.
10. Use pandas for filtering, sorting, grouping, aggregation and pivot tables.
11. For tables, ALWAYS use:

    display_table(result)

12. display_table() is already available.
13. Do NOT use st.dataframe().
14. Do NOT use st.table().
15. For charts use matplotlib or seaborn.
16. After creating a chart, use:

    st.pyplot(plt.gcf())

17. Handle missing values safely.
18. Avoid division-by-zero errors.
19. Do not modify the original df.
20. Store analysis results in variables when useful.
21. Keep generated code simple and reliable.

Example table:

result = df.groupby("Region")["Sales"].sum().reset_index()
display_table(result)

Example chart:

result = df.groupby("Region")["Sales"].sum().reset_index()

plt.figure(figsize=(10, 5))
sns.barplot(data=result, x="Region", y="Sales")
plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(plt.gcf())

Return ONLY Python code.
"""

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.1
        )

        code = response.choices[0].message.content

        # Remove markdown code fences if AI accidentally adds them
        code = re.sub(
            r"^```python\s*",
            "",
            code.strip(),
            flags=re.IGNORECASE
        )

        code = re.sub(
            r"^```\s*",
            "",
            code.strip()
        )

        code = re.sub(
            r"\s*```$",
            "",
            code.strip()
        )

        return code.strip()

    except Exception as e:

        return f"# AI Error: {e}"




st.title("📊 Nexora AI Data Analyst")

st.write(
    "Upload your CSV or Excel dataset and analyze it using natural language."
)




with st.sidebar:

    st.header("📁 Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV / Excel",
        type=["csv", "xlsx", "xls"]
    )

    st.divider()

    if st.button(
        "🗑️ Clear Analysis History",
        use_container_width=True
    ):

        st.session_state.analysis_history = []

        st.rerun()




if uploaded_file is None:

    st.info(
        "👈 Upload a CSV or Excel dataset from the sidebar to begin."
    )

    st.markdown(
        """
        ### 🚀 Nexora AI Data Analyst

        You can ask questions like:

        - What is the average sales by region?
        - Which product has the highest sales?
        - Show total sales by category.
        - Find the top 10 customers.
        - Which region has the highest profit?
        - Create a bar chart of sales by region.
        - Create a pie chart of product categories.
        - Create a pivot table of sales by region and category.
        """
    )

    st.stop()




if st.session_state.current_file_name != uploaded_file.name:

    st.session_state.analysis_history = []

    st.session_state.current_file_name = uploaded_file.name




df = load_file(uploaded_file)

if df is None:

    st.error(
        "Unable to load the dataset."
    )

    st.stop()



st.success(
    f"Loaded Successfully | Rows: {df.shape[0]} | Columns: {df.shape[1]}"
)




missing_values = int(
    df.isna().sum().sum()
)

duplicate_rows = int(
    df.duplicated().sum()
)


col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Rows",
        len(df)
    )

with col2:

    st.metric(
        "Columns",
        len(df.columns)
    )

with col3:

    st.metric(
        "Missing Values",
        missing_values
    )

with col4:

    st.metric(
        "Duplicate Rows",
        duplicate_rows
    )




st.markdown("### 👀 Dataset Preview")

display_table(
    df.head(20),
    index=False
)




st.markdown("### 📋 Column Information")

column_info = pd.DataFrame(
    {
        "Column": df.columns,
        "Data Type": [
            str(dtype)
            for dtype in df.dtypes
        ],
        "Missing": [
            int(df[col].isna().sum())
            for col in df.columns
        ],
        "Unique Values": [
            int(df[col].nunique())
            for col in df.columns
        ]
    }
)

display_table(
    column_info,
    index=False
)




st.markdown("### 🤖 AI Dataset Summary")

if st.button(
    "✨ Generate AI Summary",
    use_container_width=True
):

    with st.spinner(
        "Nexora is analyzing your dataset..."
    ):

        summary = summarize_data(df)

    st.markdown(summary)




st.markdown("### 💬 Ask Nexora")

question = st.text_input(
    "Ask a question about your dataset",
    placeholder="Example: What is the average sales by region?",
    key="question_input"
)




if st.button(
    "🔍 Analyze",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.warning(
            "Please enter a question first."
        )

    else:

        with st.spinner(
            "Nexora is analyzing your question..."
        ):

            generated_code = ask_question(
                df,
                question
            )

        

        if generated_code.startswith("# AI Error"):

            st.error(
                generated_code
            )

        else:

           

            history_item = {
                "question": question,
                "code": generated_code
            }

            st.session_state.analysis_history.append(
                history_item
            )

            # IMPORTANT:
            # Do NOT modify st.session_state.question_input here.
            # Streamlit does not allow changing a widget value
            # after the widget has already been created.

            st.rerun()




if st.session_state.analysis_history:

    st.markdown("## 🧠 Analysis History")

    for index, item in enumerate(
        st.session_state.analysis_history,
        start=1
    ):

        st.markdown(
            f"### Question {index}"
        )

        st.markdown(
            f"""
            <div class="question-box">
            💬 {item["question"]}
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.expander(
            "🧠 View Generated Code",
            expanded=False
        ):

            st.code(
                item["code"],
                language="python"
            )

        st.markdown("#### 📊 Nexora Result")

        try:

            # Clear matplotlib figures
            plt.close("all")

            exec(
                item["code"],
                {
                    "pd": pd,
                    "plt": plt,
                    "sns": sns,
                    "st": st,
                    "df": df,
                    "display_table": display_table
                }
            )

        except Exception as e:

            st.error(
                f"Analysis Error: {e}"
            )

            st.info(
                "Try asking the question in a simpler way."
            )

        st.divider()