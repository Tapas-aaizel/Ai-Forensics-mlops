from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from typing import Dict, Any, Optional
import piexif


class ExifExtractor:
    @staticmethod
    def extract_exif(image_path: str, include_location: bool = False) -> Optional[Dict[str, Any]]:
        """Extract EXIF data and convert to C2PA JSON-LD format"""
        try:
            img = Image.open(image_path)
            exif_data = img._getexif()
            
            if not exif_data:
                return None
            
            c2pa_exif = {
                "@context": {
                    "exif": "http://ns.adobe.com/exif/1.0/",
                    "tiff": "http://ns.adobe.com/tiff/1.0/",
                    "exifEX": "http://cipa.jp/exif/2.32/"
                }
            }
            
            for tag_id, value in exif_data.items():
                tag_name = TAGS.get(tag_id, tag_id)
                
                try:
                    # Camera information
                    if tag_name == "Make":
                        c2pa_exif["tiff:Make"] = str(value)
                    elif tag_name == "Model":
                        c2pa_exif["tiff:Model"] = str(value)
                    elif tag_name == "ExposureTime":
                        c2pa_exif["exif:ExposureTime"] = str(value)
                    elif tag_name == "FNumber":
                        c2pa_exif["exif:FNumber"] = float(value)
                    elif tag_name == "ISOSpeedRatings":
                        c2pa_exif["exif:ISOSpeedRatings"] = int(value)
                    elif tag_name == "DateTimeOriginal":
                        c2pa_exif["exif:DateTimeOriginal"] = str(value)
                    elif tag_name == "ColorSpace":
                        c2pa_exif["exif:ColorSpace"] = int(value)
                    elif tag_name == "DigitalZoomRatio":
                        c2pa_exif["exif:DigitalZoomRatio"] = float(value)
                    
                    # GPS data - only if explicitly allowed
                    elif tag_name == "GPSInfo" and include_location:
                        gps_data = ExifExtractor._extract_gps(value)
                        c2pa_exif.update(gps_data)
                
                except Exception:
                    # Skip problematic tags
                    continue
            
            return c2pa_exif if len(c2pa_exif) > 1 else None
        
        except Exception:
            return None
    
    @staticmethod
    def _extract_gps(gps_info: Dict) -> Dict[str, Any]:
        """Extract GPS data to C2PA format"""
        gps_data = {}
        
        for gps_tag_id, gps_value in gps_info.items():
            gps_tag_name = GPSTAGS.get(gps_tag_id, gps_tag_id)
            
            try:
                if gps_tag_name == "GPSVersionID":
                    gps_data["exif:GPSVersionID"] = ".".join(map(str, gps_value))
                elif gps_tag_name == "GPSLatitude":
                    gps_data["exif:GPSLatitude"] = ExifExtractor._format_coordinate(gps_value)
                elif gps_tag_name == "GPSLongitude":
                    gps_data["exif:GPSLongitude"] = ExifExtractor._format_coordinate(gps_value)
                elif gps_tag_name == "GPSAltitude":
                    gps_data["exif:GPSAltitude"] = str(gps_value)
                elif gps_tag_name == "GPSTimeStamp":
                    gps_data["exif:GPSTimeStamp"] = ":".join(map(str, gps_value))
                else:
                    gps_data[f"exif:GPS{gps_tag_name}"] = str(gps_value)
            except Exception:
                continue
        
        return gps_data
    
    @staticmethod
    def _format_coordinate(coord_tuple):
        """Format GPS coordinate tuple to string"""
        try:
            degrees, minutes, seconds = coord_tuple
            return f"{degrees},{minutes},{seconds}"
        except Exception:
            return str(coord_tuple)