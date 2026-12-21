import os

# Must run before app code is imported: core tests use only the example project, no models or database.
os.environ["ENABLED_PROJECTS"] = "_template"
os.environ["API_KEY"] = "test-key"
