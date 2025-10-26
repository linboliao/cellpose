import os

import numpy as np
import cv2
import geojson
import torch

from cellpose import models, io, utils
from openslide import OpenSlide
from geojson import Feature, FeatureCollection, Polygon
from osgeo import gdal, ogr
import geopandas as gpd
import json

def masks2geojson(mask, class_names=None):
    """
    将实例分割mask转换为GeoJSON格式。

    Args:
        mask: numpy数组，形状为(H, W)。每个像素值为实例ID，0表示背景。
        class_names: 列表，将类别ID映射到类别名称。

    Returns:
        GeoJSON格式的FeatureCollection。
    """
    features = []

    instance_ids = np.unique(mask)
    instance_ids = instance_ids[instance_ids != 0]

    for instance_id in instance_ids:
        binary_mask = (mask == instance_id).astype(np.uint8)

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            epsilon = 0.002 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)

            if len(approx) >= 3:  # 确保是多边形
                coordinates = []
                for point in approx:
                    x = float(point[0][0])
                    y = float(point[0][1])
                    coordinates.append([x, y])

                if coordinates[0] != coordinates[-1]:
                    coordinates.append(coordinates[0])

                polygon = Polygon([coordinates])

                area = cv2.contourArea(contour)
                x, y, w, h = cv2.boundingRect(contour)

                properties = {
                    "instance_id": int(instance_id),
                    "area": area,
                    "bbox": [x, y, w, h]
                }

                # 添加类别名称（如果提供）
                if class_names is not None and instance_id < len(class_names):
                    properties["class_name"] = class_names[instance_id]

                feature = Feature(geometry=polygon, properties=properties)
                features.append(feature)

    return FeatureCollection(features)


def masks2geojson_gdal(mask, class_names=None, output_path=None):
    """
    优化版的大规模mask转GeoJSON函数，跳过面积和边界框计算

    Args:
        mask: numpy数组，形状为(H, W)。每个像素值为实例ID，0表示背景。
        class_names: 列表，将类别ID映射到类别名称。
        output_path: 可选，输出GeoJSON文件路径。如不提供则返回字符串。

    Returns:
        如未提供output_path则返回GeoJSON字符串，否则保存为文件并返回None
    """

    gdal.UseExceptions()

    driver = gdal.GetDriverByName('MEM')
    rows, cols = mask.shape
    dataset = driver.Create('', cols, rows, 1, gdal.GDT_UInt32)

    geotransform = (0, 1, 0, rows, 0, -1)  # 注意Y方向，确保坐标正确
    dataset.SetGeoTransform(geotransform)

    band = dataset.GetRasterBand(1)
    band.WriteArray(mask)
    band.SetNoDataValue(0)
    band.FlushCache()  # 确保数据写入

    mem_driver = ogr.GetDriverByName('Memory')
    vector_ds = mem_driver.CreateDataSource('')
    srs = None  # 无投影信息（像素坐标）

    # 创建图层[1,5](@ref)
    layer = vector_ds.CreateLayer('polygons', srs, ogr.wkbPolygon)

    # 添加必要字段[1](@ref)
    layer.CreateField(ogr.FieldDefn('instance_id', ogr.OFTInteger))
    if class_names is not None:
        layer.CreateField(ogr.FieldDefn('class_name', ogr.OFTString))

    # 执行矢量化 - 核心步骤[1,3,5](@ref)
    gdal.Polygonize(band, None, layer, 0, [], callback=None)


    # 保存到文件
    geojson_driver = ogr.GetDriverByName('GeoJSON')
    output_ds = geojson_driver.CreateDataSource(output_path)
    output_ds.CopyLayer(layer, 'polygons')
    return None

def merge_geojson(a_path, b_path, output_path):
    gdf_a = gpd.read_file(a_path)
    gdf_b = gpd.read_file(b_path)

    if gdf_a.crs != gdf_b.crs:
        gdf_b = gdf_b.to_crs(gdf_a.crs)

    result_features = []

    for idx_a, row_a in gdf_a.iterrows():
        geom_a = row_a.geometry
        if not isinstance(geom_a, Polygon):
            continue

        intersects_b = gdf_b[gdf_b.geometry.intersects(geom_a)]

        if not intersects_b.empty:
            first_b = intersects_b.iloc[0]
            new_geom = first_b.geometry  # 保留b的轮廓
            new_attrs = row_a.drop('geometry').to_dict()  # 继承a的属性
            result_features.append({**new_attrs, 'geometry': new_geom})
        else:
            result_features.append(row_a.to_dict())

    result_gdf = gpd.GeoDataFrame(result_features, geometry='geometry', crs=gdf_a.crs)
    result_gdf.to_file(output_path, driver='GeoJSON')
    print(f"合并完成，结果保存至：{output_path}")


model = models.CellposeModel(gpu=True)
wsi_dir = '/NAS145/liaolinbo/Data/治疗/预实验/slides'
output_dir = '/NAS145/liaolinbo/Data/治疗/预实验/cellpose'
for f in os.listdir(wsi_dir):
    if f != '2023-69515.svs':
        continue
    wsi_path = os.path.join(wsi_dir, f)
    wsi = OpenSlide(wsi_path)
    wsi = wsi.read_region((0, 0), 0, wsi.level_dimensions[0])
    wsi_array = np.array(wsi)
    if wsi_array.dtype != np.float32:
        wsi_array = wsi_array.astype(np.float32)
    masks, flows, styles = model.eval(wsi_array, batch_size=32, flow_threshold=0.4, cellprob_threshold=0.0, normalize={"tile_norm_blocksize": 0})


    output_path = os.path.join(output_dir, f.replace('.svs', '.geojson'))
    # masks2geojson_gdal(masks, output_path=output_path)
    geojson_data = masks2geojson(masks)
    with open(output_dir.replace('.geojson','1.geojson'), "w") as f:
        geojson.dump(geojson_data, f, indent=2)
    torch.cuda.empty_cache()