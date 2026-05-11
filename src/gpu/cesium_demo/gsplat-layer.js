(function () {
  function computeWorldBounds(Cesium, bounds, localToWorld) {
    if (!bounds) {
      return null;
    }
    return Cesium.BoundingSphere.fromPoints([
      localToWorld(bounds.minX, bounds.minY, bounds.minZ),
      localToWorld(bounds.minX, bounds.minY, bounds.maxZ),
      localToWorld(bounds.minX, bounds.maxY, bounds.minZ),
      localToWorld(bounds.minX, bounds.maxY, bounds.maxZ),
      localToWorld(bounds.maxX, bounds.minY, bounds.minZ),
      localToWorld(bounds.maxX, bounds.minY, bounds.maxZ),
      localToWorld(bounds.maxX, bounds.maxY, bounds.minZ),
      localToWorld(bounds.maxX, bounds.maxY, bounds.maxZ),
    ]);
  }

  function createLocalFrame(Cesium, localToWorld) {
    const origin = localToWorld(0, 0, 0);
    const axisX = Cesium.Cartesian3.normalize(
      Cesium.Cartesian3.subtract(localToWorld(1, 0, 0), origin, new Cesium.Cartesian3()),
      new Cesium.Cartesian3()
    );
    const axisY = Cesium.Cartesian3.normalize(
      Cesium.Cartesian3.subtract(localToWorld(0, 1, 0), origin, new Cesium.Cartesian3()),
      new Cesium.Cartesian3()
    );
    const axisZ = Cesium.Cartesian3.normalize(
      Cesium.Cartesian3.subtract(localToWorld(0, 0, 1), origin, new Cesium.Cartesian3()),
      new Cesium.Cartesian3()
    );

    function worldToLocalVector(vector) {
      return {
        x: Cesium.Cartesian3.dot(vector, axisX),
        y: Cesium.Cartesian3.dot(vector, axisY),
        z: Cesium.Cartesian3.dot(vector, axisZ),
      };
    }

    function worldToLocalPoint(point) {
      const delta = Cesium.Cartesian3.subtract(point, origin, new Cesium.Cartesian3());
      return worldToLocalVector(delta);
    }

    return {
      origin,
      axisX,
      axisY,
      axisZ,
      worldToLocalPoint,
      worldToLocalVector,
    };
  }

  async function createGsplatLayer(options) {
    const { Cesium, viewer, source, localToWorld, name } = options;
    const adapter = window.gsplatRuntimeAdapter;
    if (!adapter) {
      throw new Error('gsplatRuntimeAdapter 未加载');
    }

    console.info('[gsplat-layer] create start', {
      name,
      filename: source?.filename,
    });
    const runtime = await adapter.acquireRuntime();
    const gsplatPayload = await adapter.loadGSplat(runtime, source);
    const handle = adapter.createSplatResource(runtime, gsplatPayload, name);
    const worldBounds = computeWorldBounds(Cesium, gsplatPayload.bounds, localToWorld);
    const localFrame = createLocalFrame(Cesium, localToWorld);

    handle.entity.setLocalScale(1, 1, 1);
    handle.entity.setPosition(0, 0, 0);
    handle.entity.setRotation(0, 0, 0, 1);

    const removePreRender = viewer.scene.preRender.addEventListener(() => {
      adapter.syncCesiumCamera(runtime, Cesium, viewer, localFrame);
    });

    console.info('[gsplat-layer] create success', {
      name,
      vertexCount: gsplatPayload.vertexCount,
      hasLocalBounds: !!gsplatPayload.bounds,
      hasWorldBounds: !!worldBounds,
    });

    return {
      mode: 'gaussian',
      vertexCount: gsplatPayload.vertexCount,
      setVisible(visible) {
        console.info('[gsplat-layer] setVisible', {
          name,
          visible: !!visible,
        });
        handle.entity.enabled = !!visible;
        adapter.syncCesiumCamera(runtime, Cesium, viewer, localFrame);
      },
      destroy() {
        console.info('[gsplat-layer] destroy', { name });
        removePreRender();
        adapter.destroySplatResource(runtime, handle);
        adapter.releaseRuntime(runtime);
      },
      getBounds() {
        return gsplatPayload.bounds;
      },
      getWorldBounds() {
        return worldBounds;
      },
      supportsPicking() {
        return false;
      },
    };
  }

  window.createGsplatLayer = createGsplatLayer;
})();
