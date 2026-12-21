#!/usr/bin/env python3
"""
Vessel History Query Script for PostgreSQL/PostGIS
"""
import traceback
import logging
from typing import List, Dict, Any

from app.projects.vessel_prediction import constants
from app.db.postgres import Database

logger = logging.getLogger(__name__)

vessel_history_table = f"{constants.DATABASE.AIS.SCHEMA}.{constants.DATABASE.AIS.VESSEL_PINGS_TABLE}"

class VesselHistoryQuery:
    def __init__(self):
        # Database() pools its own connections (see database_query.py) and
        # shares that pool with any other Database() instance using the same
        # config -- e.g. VesselTrajectoryPredictionQuery in the same process,
        # such as inside server.py. Using the same shared class here instead
        # of a second, separate connection implementation avoids duplicate
        # pools and duplicate DB-config code.
        self.db = Database()
        logger.info(f"Database config: host={self.db.config['host']}, port={self.db.config['port']}, db={self.db.config['database']}")
    
    def query_vessel_history(self, request: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Query vessel history from PostgreSQL/PostGIS
        """
        # NOTE: no manual release/close needed anywhere below -- `with
        # self.db.cursor()` already returns the connection to the shared pool
        # on exit (see database_query.py), success or failure alike.

        try:
            with self.db.cursor() as (conn, cur):
                # Build the query using the actual table schema
                query = f"""
                SELECT DISTINCT ON ({constants.POSTGRESQL.VESSEL_KEY_COL}, {constants.POSTGRESQL.TIMESTAMP_COL})
                    {constants.POSTGRESQL.NAME_COL},
                    {constants.POSTGRESQL.CALLSIGN_COL},
                    {constants.POSTGRESQL.IMO_COL},
                    {constants.POSTGRESQL.MMSI_COL},
                    {constants.POSTGRESQL.FLAG_COL},
                    {constants.POSTGRESQL.TYPE_COL},
                    {constants.POSTGRESQL.LENGTH_COL},
                    {constants.POSTGRESQL.GROSS_COL},
                    {constants.POSTGRESQL.SOG_COL},
                    {constants.POSTGRESQL.COG_COL},
                    {constants.POSTGRESQL.HOG_COL},
                    {constants.POSTGRESQL.LAT_COL},
                    {constants.POSTGRESQL.LON_COL},
                    {constants.POSTGRESQL.TIMESTAMP_COL},
                    EXTRACT(EPOCH FROM time_stamp)::BIGINT AS {constants.POSTGRESQL.EPOCH_COL},
                    {constants.POSTGRESQL.VESSEL_KEY_COL}
                FROM {vessel_history_table}
                WHERE {constants.POSTGRESQL.TIMESTAMP_COL} BETWEEN to_timestamp(%(start_timestamp)s) AND to_timestamp(%(end_timestamp)s)
                """
                
                params = {
                    'start_timestamp':  request.get('startTimestamp'),
                    'end_timestamp':    request.get('endTimestamp'),
                    'limit':            request.get('limit', 10000) # limit to 10000 vessels per timestamp
                }
                
                # Add bounding box filter using PostGIS
                if 'minLat' in request and 'maxLat' in request:
                    query += f"""
                        AND ST_Within(
                            {constants.POSTGRESQL.GEOM_COL}, 
                            ST_MakeEnvelope(%(min_lon)s, %(min_lat)s, %(max_lon)s, %(max_lat)s, 4326)
                        )
                    """
                    params.update({
                        'min_lat': request.get('minLat'),
                        'max_lat': request.get('maxLat'),
                        'min_lon': request.get('minLon'),
                        'max_lon': request.get('maxLon')
                    })
                
                # Add vessel type filter
                # if request.get('vesselTypes') and len(request['vesselTypes']) > 0:
                #     placeholders = ','.join(['%s'] * len(request['vesselTypes']))
                #     query += f" AND type IN ({placeholders})"
                #     params['vessel_types'] = request['vesselTypes']

                # Add vessel type filter
                if request.get('vesselTypes') and len(request['vesselTypes']) > 0:
                    vessel_type_placeholders = ','.join(
                        [f'%(vessel_type_{i})s' for i in range(len(request['vesselTypes']))]
                    )
                    query += f" AND type IN ({vessel_type_placeholders})"
                    for i, vt in enumerate(request['vesselTypes']):
                        params[f'vessel_type_{i}'] = vt
                
                # Order by vessel_key and time_stamp to get the latest ping for each vessel
                query += f"""
                    ORDER BY {constants.POSTGRESQL.VESSEL_KEY_COL}, {constants.POSTGRESQL.TIMESTAMP_COL} DESC
                    LIMIT %(limit)s
                """
                
                logger.info(f"Executing query with params: {params}")
                cur.execute(query, params)
                results = cur.fetchall()

                # Convert to list of dicts matching VesselHistoryInfo
                vessels = [
                    {
                        'vesselName':       row[constants.POSTGRESQL.NAME_COL] or '',
                        'callSign':         row[constants.POSTGRESQL.CALLSIGN_COL] or '',
                        'imoNumber':        str(row[constants.POSTGRESQL.IMO_COL] or ''),
                        'mmsiNumber':       str(row[constants.POSTGRESQL.MMSI_COL] or ''),
                        'flag':             row[constants.POSTGRESQL.FLAG_COL] or '',
                        'vesselType':       row[constants.POSTGRESQL.TYPE_COL] or '',
                        'vesselLength':     float(row[constants.POSTGRESQL.LENGTH_COL] or 0),
                        'vesselBreadth':    0.0,
                        'speed':            float(row[constants.POSTGRESQL.SOG_COL] or 0),
                        'course':           float(row[constants.POSTGRESQL.COG_COL] or 0),
                        'heading':          float(row[constants.POSTGRESQL.HOG_COL] or 0),
                        'latitudeDegrees':  float(row[constants.POSTGRESQL.LAT_COL] or 0),
                        'longitudeDegrees': float(row[constants.POSTGRESQL.LON_COL] or 0),
                        'timeStamp':        row[constants.POSTGRESQL.TIMESTAMP_COL].isoformat() if row[constants.POSTGRESQL.TIMESTAMP_COL] else '',
                        'epochTime':        row[constants.POSTGRESQL.EPOCH_COL] or 0,
                        'vesselId':         row[constants.POSTGRESQL.VESSEL_KEY_COL] or '',
                        'grossTonnage':     float(row[constants.POSTGRESQL.GROSS_COL] or 0),
                        'netTonnage':       0.0,
                        'deadWeight':       0.0,
                    }
                    for row in results
                ]

                
                logger.info(f"Found {len(vessels)} vessels")
                return vessels
                
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            logger.error(traceback.format_exc())
            raise
