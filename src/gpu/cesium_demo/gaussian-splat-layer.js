(function () {
  function computeWorldBounds(Cesium, points, localToWorld) {
    if (!points.length) {
      return null;
    }
    const worldPoints = points.map((point) => localToWorld(point.x, point.y, point.z));
    return Cesium.BoundingSphere.fromPoints(worldPoints);
  }

  function createPointsFallbackLayer(options) {
    const {
      Cesium,
      viewer,
      parsed,
      localToWorld,
      pointSize,
    } = options;

    const collection = new Cesium.PointPrimitiveCollection();
    collection.show = false;
    viewer.scene.primitives.add(collection);

    for (let index = 0; index < parsed.positions.length; index += 1) {
      const point = parsed.positions[index];
      const offset = index * 4;
      collection.add({
        position: localToWorld(point.x, point.y, point.z),
        pixelSize: pointSize,
        color: new Cesium.Color(
          parsed.colors[offset],
          parsed.colors[offset + 1],
          parsed.colors[offset + 2],
          parsed.colors[offset + 3]
        ),
        disableDepthTestDistance: Number.POSITIVE_INFINITY
      });
    }

    return {
      mode: 'points',
      setVisible(visible) {
        collection.show = !!visible;
      },
      destroy() {
        viewer.scene.primitives.remove(collection);
      },
      getBounds() {
        return parsed.bounds;
      },
      getWorldBounds() {
        return computeWorldBounds(Cesium, parsed.positions, localToWorld);
      },
      supportsPicking() {
        return false;
      }
    };
  }

  function createGaussianSplatLayer(options) {
    const {
      Cesium,
      viewer,
      localToWorld,
      source,
      parsed,
      pointSize = 4,
      name = 'gaussian-layer',
    } = options;

    if (!parsed) {
      throw new Error('点云数据为空');
    }

    if (parsed.mode === 'gaussian') {
      if (!window.createGsplatLayer) {
        throw new Error('createGsplatLayer 未加载');
      }
      return window.createGsplatLayer({
        Cesium,
        viewer,
        source,
        localToWorld,
        name,
      });
    }

    if (!parsed.positions?.length) {
      throw new Error('点云数据为空');
    }

    return createPointsFallbackLayer({
      Cesium,
      viewer,
      parsed,
      localToWorld,
      pointSize,
    });
  }

  window.createGaussianSplatLayer = createGaussianSplatLayer;
})();
