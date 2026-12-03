"""
Author: Siddharth Srivastava
"""
import math
import re

tube_lines = ['bakerloo', 'central', 'circle', 'district', 'hammersmith-city', 'jubilee', 'metropolitan', 'northern', 'piccadilly', 'victoria', 'waterloo-city']

class Station:
    '''
    Holds a single station on the Tube network, with its id, name, zone(s), and lat/lon coordinates.
    '''
    def __init__(self, station_id:str, station_name:str, interchange_lines:list, zones:str, lat:float, lon:float):
        if not isinstance(station_id, str):
            raise TypeError(f'station_id must be a str: found {type(station_id).__name__}')
        if not isinstance(station_name, str):
            raise TypeError(f'station_name must be a str: found {type(station_name).__name__}')
        # bool is a subclass of int, so exclude it explicitly
        for name, value in (('lat', lat), ('lon', lon)):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f'{name} must be a number: found {type(value).__name__}')

        self.station_id = station_id
        self.station_name = station_name
        self.zones = [zone.strip() for zone in re.compile(r'[+/]').split(zones)]

        # check that lat and lon are within bounds
        if not -90.0 <= lat <= 90.0:
            raise Exception(f'latitude out of bounds: found {lat}')

        if not -180.0 <= lon <= 180.0:
            raise Exception(f'longitude out of bounds: found {lon}')

        # Parse interchange lines to a list of line_ids    
        self.interchange_lines:list[str] = [int_line['id'] for int_line in interchange_lines]

        self.lat = lat
        self.lon = lon

    def is_interchange(self) -> bool:
        return len(set(tube_lines).intersection(self.interchange_lines)) > 1

    def distance_to(self, other:"Station") -> float:
        '''
        Compute the haversine distance from self to other
        '''
        def _hav(theta):
            return math.sin(math.radians(theta) / 2)**2

        phi_1, phi_2 = self.lat, other.lat
        lambda_1, lambda_2 = self.lon, other.lon
        delta_phi = phi_2 - phi_1
        delta_lambda = lambda_2 - lambda_1

        hav_theta = _hav(delta_phi) + math.cos(math.radians(phi_1))*math.cos(math.radians(phi_2))*_hav(delta_lambda)

        theta = 2 * math.asin(math.sqrt(hav_theta)) # in radians!

        return theta * 6371.0 # theta * the average radius of the earth (in km)

    def __repr__(self):
        return f'Station(station_id={self.station_id}, station_name={self.station_name}, zones={self.zones}, lat={self.lat}, lon={self.lon}, interchange_lines={self.interchange_lines})'

    def __eq__(self, other):
        if not isinstance(other, Station):
            return NotImplemented
        return self.station_id == other.station_id

    def __hash__(self):
        return hash(self.station_id)

    def __str__(self):
        return f"{self.station_name} ({self.station_id})"
