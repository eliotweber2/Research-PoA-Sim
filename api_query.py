import requests

endpoint = "https://data.transportation.gov/resource/42um-tgh5.geojson"

state_id = 36

county_ids = [36005, 36047, 36061, 36081, 13245]

r = requests.get(endpoint,params={
    "$where": f"stateid={state_id}", 
    "$limit": 1
})

print(r.url)
print(r.text)
print(r.status_code)