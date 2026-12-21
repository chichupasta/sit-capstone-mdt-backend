#!/usr/bin/env python3
"""
Vessel Trajectory Prediction Query Script for PostgreSQL/PostGIS
"""
import traceback
import logging
from typing import List, Dict, Any

from app.projects.vessel_prediction import constants
from app.db.postgres import Database

logger = logging.getLogger(__name__)

vessel_table = f"{constants.DATABASE.AIS.SCHEMA}.{constants.DATABASE.AIS.VESSEL_PINGS_TABLE}"

class VesselTrajectoryPredictionQuery:
    def __init__(self):
        # Initialize the Database class which handles connection config
        self.db = Database()
        logger.info(f"Database config: host={self.db.config['host']}, port={self.db.config['port']}, db={self.db.config['database']}")
    
    def query_vessel_ping_history(self, request: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Query vessel history from PostgreSQL/PostGIS.
        List of pings from a requested vessel.
        """
        
        try:
            with self.db.cursor() as (conn, cur):
                # Build the query using the actual table schema
                query = f"""
                    SELECT * FROM (
                        SELECT *, EXTRACT(EPOCH FROM {constants.POSTGRESQL.TIMESTAMP_COL})::BIGINT AS {constants.POSTGRESQL.EPOCH_COL}
                        FROM {vessel_table}
                        WHERE {constants.POSTGRESQL.VESSEL_KEY_COL} = %(vessel_key)s
                        AND {constants.POSTGRESQL.TIMESTAMP_COL} <= to_timestamp(%(curr_timestamp)s)
                        ORDER BY {constants.POSTGRESQL.TIMESTAMP_COL} DESC
                        LIMIT %(limit)s
                    ) sub
                    ORDER BY {constants.POSTGRESQL.TIMESTAMP_COL} ASC
                """
                
                params = {
                    'curr_timestamp':   request.get('currentTimestamp'),
                    'vessel_key':       request.get('vesselID'),
                    'limit':            request.get('limit', 60)
                }
                
                # logger.info(f"Executing query with params: {params}")
                cur.execute(query, params)
                results = cur.fetchall()
                
                # Convert to list of dicts matching VesselHistoryInfo
                pings = []
                for row in results:
                    vessel_ping = {
                        constants.AIS.NAME_COL:         row.get(constants.POSTGRESQL.NAME_COL, ''),
                        constants.AIS.CALLSIGN_COL:     row.get(constants.POSTGRESQL.CALLSIGN_COL, ''),
                        constants.AIS.IMO_COL:          str(row.get(constants.POSTGRESQL.IMO_COL, '')),
                        constants.AIS.MMSI_COL:         str(row.get(constants.POSTGRESQL.MMSI_COL, '')),
                        constants.AIS.FLAG_COL:         row.get(constants.POSTGRESQL.FLAG_COL, ''),
                        constants.AIS.TYPE_COL:         row.get(constants.POSTGRESQL.TYPE_COL, ''),
                        constants.AIS.LENGTH_COL:       float(row.get(constants.POSTGRESQL.LENGTH_COL, 0) or 0),
                        constants.AIS.SOG_COL:          float(row.get(constants.POSTGRESQL.SOG_COL, 0) or 0),
                        constants.AIS.SOW_COL:          float(row.get(constants.POSTGRESQL.SOW_COL, 0) or 0),
                        constants.AIS.COG_COL:          float(row.get(constants.POSTGRESQL.COG_COL, 0) or 0),
                        constants.AIS.COW_COL:          float(row.get(constants.POSTGRESQL.COW_COL, 0) or 0),
                        constants.AIS.HOG_COL:          float(row.get(constants.POSTGRESQL.HOG_COL, 0) or 0),
                        constants.AIS.HOW_COL:          float(row.get(constants.POSTGRESQL.HOW_COL, 0) or 0),
                        constants.AIS.LAT_COL:          float(row.get(constants.POSTGRESQL.LAT_COL, 0) or 0),
                        constants.AIS.LON_COL:          float(row.get(constants.POSTGRESQL.LON_COL, 0) or 0),
                        constants.AIS.TIMESTAMP_COL:    row.get(constants.POSTGRESQL.TIMESTAMP_COL).isoformat() if row.get(constants.POSTGRESQL.TIMESTAMP_COL) else '',
                        constants.VESSEL_KEY_COL:       row.get(constants.POSTGRESQL.VESSEL_KEY_COL, ''),
                        constants.VESSEL_KEY_TYPE_COL:  row.get(constants.POSTGRESQL.VESSEL_KEY_TYPE_COL, ''),
                        constants.AIS.GROSS_COL:        float(row.get(constants.POSTGRESQL.GROSS_COL, 0) or 0),
                        
                        # 'epochTime': row.get({constants.POSTGRESQL.EPOCH_COL}, 0),
                    }
                    pings.append(vessel_ping)
                
                logger.info(f"Found {len(pings)} vessel pings")
                return pings
                
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            logger.error(traceback.format_exc())
            raise

    def query_vessel_ping_future(self, request: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Query vessel future history from PostgreSQL/PostGIS.
        List of pings from a requested vessel.
        """
        # 15 minutes into the future
        # (+ another minute to get 15th minute ping)
        seconds = (15 + 1) * 60

        try:
            with self.db.cursor() as (conn, cur):
                # Build the query using the actual table schema
                query = f"""
                    SELECT {constants.POSTGRESQL.LAT_COL}, {constants.POSTGRESQL.LON_COL}, {constants.POSTGRESQL.SOG_COL}, {constants.POSTGRESQL.COG_COL},
                    EXTRACT(EPOCH FROM {constants.POSTGRESQL.TIMESTAMP_COL})::BIGINT AS {constants.POSTGRESQL.EPOCH_COL}
                    FROM {vessel_table}
                    WHERE {constants.POSTGRESQL.VESSEL_KEY_COL} = %(vessel_key)s
                        AND {constants.POSTGRESQL.TIMESTAMP_COL} >= to_timestamp(%(curr_timestamp)s)
                        AND {constants.POSTGRESQL.TIMESTAMP_COL} < to_timestamp(%(curr_timestamp)s + {seconds})
                    ORDER BY {constants.POSTGRESQL.TIMESTAMP_COL} ASC
                """
                
                params = {
                    'curr_timestamp':   request.get('currentTimestamp'),
                    'vessel_key':       request.get('vesselID'),
                    'limit':            request.get('limit', 60)
                }
                
                # logger.info(f"Executing query with params: {params}")
                cur.execute(query, params)
                results = cur.fetchall()
                
                # Convert to list of dicts matching VesselHistoryInfo
                pings = []
                for row in results:
                    vessel_ping = {
                        constants.AIS.LAT_COL:      float(row.get(constants.POSTGRESQL.LAT_COL, 0) or 0),
                        constants.AIS.LON_COL:      float(row.get(constants.POSTGRESQL.LON_COL, 0) or 0),
                        constants.AIS.SOG_COL:      float(row.get(constants.POSTGRESQL.SOG_COL, 0) or 0),
                        constants.AIS.COG_COL:      float(row.get(constants.POSTGRESQL.COG_COL, 0) or 0),
                        constants.AIS.EPOCH_COL:    (row.get(constants.POSTGRESQL.EPOCH_COL, 0) or 0),
                    }
                    pings.append(vessel_ping)
                
                logger.info(f"Found {len(pings)} vessel pings")
                return pings
                
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            logger.error(traceback.format_exc())
            raise
