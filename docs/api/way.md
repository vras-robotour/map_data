# Way

`MapData.run_parse()` creates `Way` objects. Geometry is in the Universal Transverse Mercator (UTM) zone of the parent `MapData`. Convert a point with `utm.to_latlon(x, y, md.zone_number, md.zone_letter)`.

::: map_data.utils.way.Way
    options:
      show_root_heading: false
      heading_level: 3
