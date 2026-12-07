import requests

endpoint = "https://data.transportation.gov/resource/42um-tgh5.json"

r = requests.post(endpoint, params={
    "pageNumber": "1",
    "pageSize": "10"
})

print(r.url)
print(r.text)
print(r.status_code)