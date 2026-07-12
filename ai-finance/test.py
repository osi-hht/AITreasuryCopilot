from google.auth import default

creds, project = default()
print("Credentials loaded for project:", project)
