import os

# The wider reviewed corpus is the default for tests. test_scope.py covers the strict PDF scope.
os.environ["SOURCE_SCOPE"] = "domains"
os.environ["DISABLED_BUREAUS"] = ""
os.environ["HF_LOCAL_FALLBACK"] = "0"
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
os.environ["GEMINI_MODEL"] = "gemini-3.1-flash-lite"
