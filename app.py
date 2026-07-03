import os
import io
import pandas as pd
import streamlit as st
import anthropic  # Claude SDK [web:281][web:284]

# ---------- CONFIG & CLIENT ----------

# Claude API key must be set in your environment:
# export ANTHROPIC_API_KEY="your-claude-api-key-here" [web:280][web:283]
CLAUDE_MODEL = "claude-opus-4-8"  # use a model your account supports [web:289] (CLAUDE_MODEL = "claude-3-5-sonnet-latest", CLAUDE_MODEL = "claude-sonnet-5")

anthropic_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env by default [web:281][web:284]


def call_llm_system_report(system_prompt: str, user_prompt: str) -> str:
    """
    Call Claude to generate a report based on the CSV-derived prompt.
    """
    response = anthropic_client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=2000,
        system=system_prompt,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_prompt,
                    }
                ],
            }
        ],
    )
    # Extract text blocks from Claude response. [web:281][web:284]
    text_parts = [
        block.text
        for block in response.content
        if getattr(block, "type", None) == "text"
    ]
    return "\n\n".join(text_parts) if text_parts else ""


# ---------- STREAMLIT APP ----------

def build_user_prompt_from_df(df: pd.DataFrame, experiment_name: str | None) -> str:
    """
    Turn the uploaded CSV into a concise description for Claude.
    Adapt this to your real schema.
    """
    preview = df.head(10).to_markdown(index=False)
    cols = ", ".join(df.columns)

    extra = ""
    if experiment_name:
        extra = f" The experiment is called '{experiment_name}'."

    return (
        "You are an expert data analyst.\n\n"
        f"The user has uploaded a CSV file with columns: {cols}.\n"
        f"Here is a preview of the first 10 rows:\n\n{preview}\n\n"
        "Generate a clear, concise report describing key patterns, anomalies, and any recommendations. "
        "Structure the answer with headings and short paragraphs, and avoid code in the final answer."
        f"{extra}"
    )


def main():
    st.set_page_config(
        page_title="AI Experiment Report Generator",
        page_icon="📊",
        layout="wide",
    )

    st.title("AI Experiment Report Generator (Claude)")
    st.write(
        "Upload a CSV (for example `sample_experiment.csv`) and Claude will generate a summary report."
    )

    # Optional extra input (e.g. experiment name / description)
    experiment_name = st.text_input(
        "Experiment name (optional)",
        value="Sample Experiment Report",
        help="Give a short name or description to help Claude contextualize the report.",
    )

    uploaded_file = st.file_uploader(
        "Upload your experiment CSV",
        type=["csv"],
        help="Upload a .csv file containing your experiment results.",
    )

    if uploaded_file is not None:
        try:
            # Read CSV into pandas
            bytes_buf = io.BytesIO(uploaded_file.read())
            df = pd.read_csv(bytes_buf)

            st.subheader("Data preview")
            st.dataframe(df.head(20))

            if st.button("Generate AI report with Claude"):
                with st.spinner("Calling Claude API and generating report..."):
                    system_prompt = (
                        "You are a helpful assistant that writes clear experiment reports "
                        "for non-technical users based on tabular data."
                    )
                    user_prompt = build_user_prompt_from_df(df, experiment_name)

                    try:
                        report = call_llm_system_report(system_prompt, user_prompt)
                    except Exception as e:
                        st.error(
                            f"Error while calling Claude API: {e}\n\n"
                            "Check that ANTHROPIC_API_KEY is set and the model name is correct."
                        )
                        return

                    st.subheader("Generated report")
                    st.markdown(report)

        except Exception as e:
            st.error(f"Failed to read CSV file: {e}")

    else:
        st.info("Upload a CSV file to get started.")


if __name__ == "__main__":
    main()