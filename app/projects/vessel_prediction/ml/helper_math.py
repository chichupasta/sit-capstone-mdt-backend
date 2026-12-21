# Imports
from math import radians, cos, sin, asin, sqrt

import numpy as np


# Math Functions
def _deg_to_rad(deg):
    return deg * np.pi / 180.0

def _rad_to_deg(rad):
    return rad * 180.0 / np.pi

def _knots_to_ms(knots):
    return knots * 0.514444

def _ms_to_knots(ms):
    return ms / 0.514444

def _m_to_km(m):
    return m * 0.001

def _km_to_m(km):
    return km * 1000

# distance between 2 lat lons
def haversine(lat1, lon1, lat2, lon2):
    # earth radius in kilometers
    R = 6371.0
    
    # convert degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # differences
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    # haversine formula
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * asin(sqrt(a))
    
    return R * c

# hex to rgba
def _hex_to_rgba(hex_colour: str, alpha: float) -> str:
    hex_colour = hex_colour.lstrip('#')
    r = int(hex_colour[0:2], 16)
    g = int(hex_colour[2:4], 16)
    b = int(hex_colour[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'
