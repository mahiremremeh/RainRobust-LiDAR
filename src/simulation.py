"""Record one episode on an exclusively owned, local CARLA server."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from queue import Queue
import random
import time

import carla
import numpy as np
import yaml

from .control import PID, pursuit
from .geometry import annotation


def synchronized(queue, frame, timeout=10):
    deadline = time.monotonic() + timeout
    while True:
        sample = queue.get(timeout=max(0, deadline - time.monotonic()))
        if sample.frame == frame:
            return sample
        if sample.frame > frame:
            raise RuntimeError(f"Missed frame {frame}, received {sample.frame}")


def route_from(waypoint, length=300):
    route = [waypoint]
    for _ in range(length):
        choices = route[-1].next(1.0)
        if not choices:
            break
        route.append(min(choices, key=lambda w: (w.road_id, w.lane_id, w.s)))
    return route


def xyz(location):
    return np.array([location.x, location.y, location.z])


def collect(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    frames = args.frames if args.frames is not None else cfg["frames"]
    seed = cfg["seed"] if args.seed is None else args.seed
    speed_goal = cfg["speed_kmh"] if args.speed is None else args.speed
    traffic = cfg["traffic"] if args.traffic is None else args.traffic
    if frames <= 0 or traffic < 0 or cfg["step"] <= 0:
        raise ValueError("Invalid recording settings")
    rng = random.Random(seed)
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(60)
    if client.get_server_version() != client.get_client_version():
        raise RuntimeError("CARLA server/client mismatch")
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != cfg["map"]:
        world = client.load_world(cfg["map"])
    road = world.get_map()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    library = world.get_blueprint_library()
    with ExitStack() as cleanup:
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.no_rendering_mode = not args.camera
        settings.fixed_delta_seconds = cfg["step"]
        world.apply_settings(settings)
        cleanup.callback(world.apply_settings, original)
        old_weather = world.get_weather()
        weather = world.get_weather()
        weather.precipitation = cfg["precipitation"]
        world.set_weather(weather)
        weather_fields = {
            key: getattr(weather, key)
            for key in dir(weather)
            if not key.startswith("_")
            and isinstance(getattr(weather, key), (int, float))
        }
        cleanup.callback(world.set_weather, old_weather)
        starts = road.get_spawn_points()
        rng.shuffle(starts)
        kind = getattr(args, "road", "any")
        for spawn in starts:
            route = route_from(
                road.get_waypoint(spawn.location), getattr(args, "route_m", 300)
            )
            if len(route) < 30:
                continue
            headings = np.unwrap(np.radians([w.transform.rotation.yaw for w in route]))
            bend = np.degrees(np.ptp(headings))
            if (
                kind == "any"
                or (kind == "straight" and bend < 8)
                or (kind == "gentle" and 12 <= bend < 45)
                or (kind == "sharp" and bend >= 55)
            ):
                break
        else:
            raise RuntimeError(f"No {kind} route found")
        side = spawn.get_right_vector()
        spawn.location += carla.Location(x=side.x * args.offset, y=side.y * args.offset)
        ego = world.spawn_actor(library.find(cfg["cars"][0]), spawn)
        cleanup.callback(ego.destroy)
        poses = np.array([xyz(w.transform.location) for w in route])
        actors = []
        candidates = []
        for waypoint in route[20::16]:
            nearby = waypoint.get_right_lane()
            loc = (
                nearby
                if nearby and nearby.lane_type == carla.LaneType.Driving
                else waypoint
            )
            transform = loc.transform
            transform.location.z += 0.5
            candidates.append(transform)
        for transform in candidates + starts:
            if len(actors) >= traffic:
                break
            actor = world.try_spawn_actor(
                library.find(rng.choice(cfg["cars"])), transform
            )
            if actor:
                actors.append(actor)
                cleanup.callback(actor.destroy)
        sensor_bp = library.find("sensor.lidar.ray_cast")
        for key, value in dict(
            channels=cfg["channels"],
            range=cfg["range_m"],
            rotation_frequency=1 / cfg["step"],
            points_per_second=cfg["points_per_second"],
            atmosphere_attenuation_rate=0,
            dropoff_general_rate=0,
            dropoff_zero_intensity=0,
            noise_stddev=0,
        ).items():
            sensor_bp.set_attribute(key, str(value))
        lidar = world.spawn_actor(
            sensor_bp, carla.Transform(carla.Location(z=cfg["height_m"])), attach_to=ego
        )
        cleanup.callback(lidar.destroy)
        queue = Queue()
        lidar.listen(queue.put)
        cleanup.callback(lidar.stop)
        collisions = Queue()
        sensor = world.spawn_actor(
            library.find("sensor.other.collision"), carla.Transform(), attach_to=ego
        )
        cleanup.callback(sensor.destroy)
        sensor.listen(collisions.put)
        cleanup.callback(sensor.stop)
        camera_queue = Queue()
        if args.camera:
            bp = library.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", "800")
            bp.set_attribute("image_size_y", "450")
            camera = world.spawn_actor(
                bp,
                carla.Transform(carla.Location(x=-6, z=3), carla.Rotation(pitch=-12)),
                attach_to=ego,
            )
            cleanup.callback(camera.destroy)
            camera.listen(camera_queue.put)
            cleanup.callback(camera.stop)
        pid = PID(*cfg["pid"])
        progress = 0
        for index in range(frames):
            frame = world.tick()
            measurement = synchronized(queue, frame)
            snap = world.get_snapshot()
            if (
                snap.frame != frame
                or abs(snap.timestamp.elapsed_seconds - measurement.timestamp) > 1e-4
            ):
                raise RuntimeError("Sensor and world clocks disagree")
            if args.camera:
                image = synchronized(camera_queue, frame)
                if index in (0, frames // 2, frames - 1):
                    image.save_to_disk(str(out / f"camera-{frame}.png"))
            points = (
                np.frombuffer(measurement.raw_data, dtype=np.float32)
                .reshape(-1, 4)
                .copy()
            )
            if not len(points) or not np.isfinite(points).all():
                raise ValueError("Invalid LiDAR scan")
            points[:, 1] *= -1
            sensor_world = np.array(measurement.transform.get_matrix())
            ego_snap = snap.find(ego.id)
            ego_tf = ego_snap.get_transform()
            labels = []
            for actor in actors:
                actor_state = snap.find(actor.id)
                tf = actor_state.get_transform()
                waypoint = road.get_waypoint(tf.location)
                ahead = waypoint.next(6.0)
                if ahead:
                    goal = min(ahead, key=lambda w: (w.road_id, w.lane_id, w.s))
                    local_goal = (
                        np.array(tf.get_inverse_matrix())
                        @ np.r_[xyz(goal.transform.location), 1.0]
                    )
                    npc_steer = pursuit(local_goal, 2.7, math.radians(60))
                    speed = np.linalg.norm(xyz(actor_state.get_velocity()))
                    npc_accel = float(np.clip(0.35 * (6.5 - speed), -1, 1))
                    actor.apply_control(
                        carla.VehicleControl(
                            steer=npc_steer,
                            throttle=max(0.0, npc_accel),
                            brake=max(0.0, -npc_accel),
                        )
                    )
                else:
                    actor.apply_control(carla.VehicleControl(brake=1.0))
                box = actor.bounding_box
                local = carla.Transform(box.location, box.rotation)
                label = annotation(
                    sensor_world,
                    np.array(snap.find(actor.id).get_transform().get_matrix()),
                    np.array(local.get_matrix()),
                    xyz(box.extent),
                    points,
                )
                label.update(id=actor.id, blueprint=actor.type_id, category="Car")
                labels.append(label)
            started = time.perf_counter()
            position = xyz(ego_tf.location)
            section = poses[progress : progress + 16]
            progress += int(np.argmin(np.linalg.norm(section - position, axis=1)))
            velocity = np.linalg.norm(xyz(ego_snap.get_velocity()))
            accel = pid.step(speed_goal / 3.6 - velocity, cfg["step"])
            target_index = min(
                len(route) - 1,
                progress
                + round(cfg["lookahead_base"] + velocity * cfg["lookahead_gain"]),
            )
            target = (
                np.array(ego_tf.get_inverse_matrix()) @ np.r_[poses[target_index], 1]
            )
            steer = pursuit(
                target, cfg["wheelbase"], math.radians(cfg["max_steer_deg"])
            )
            command = carla.VehicleControl(
                throttle=max(0.0, accel), brake=max(0.0, -accel), steer=steer
            )
            elapsed = time.perf_counter() - started
            ego.apply_control(command)
            right = xyz(route[progress].transform.get_right_vector())
            meta = dict(
                frame=frame,
                time=measurement.timestamp,
                episode=out.name,
                seed=seed,
                ego_world=ego_tf.get_matrix(),
                sensor_world=sensor_world.tolist(),
                precipitation=weather.precipitation,
                labels=labels,
                route_index=progress,
                speed_kmh=velocity * 3.6,
                speed_target_kmh=speed_goal,
                reference=poses[progress].tolist(),
                cte=float((position - poses[progress]) @ right),
                steer=steer,
                control_seconds=elapsed,
            )
            np.savez(out / f"{frame:08}.npz", points=points, meta=json.dumps(meta))
            if progress == len(route) - 1:
                break
        manifest = dict(
            config=cfg,
            seed=seed,
            traffic_spawned=len(actors),
            frames=index + 1,
            speed_kmh=speed_goal,
            initial_offset=args.offset,
            road=kind,
            heading_span_deg=float(bend),
            route_waypoints=len(route),
            route_finished=progress == len(route) - 1,
            weather=weather_fields,
            collisions=collisions.qsize(),
            server=client.get_server_version(),
        )
    (out / "episode.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/scenario.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--traffic", type=int)
    parser.add_argument("--speed", type=float)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--camera", action="store_true")
    parser.add_argument(
        "--road", choices=["any", "straight", "gentle", "sharp"], default="any"
    )
    parser.add_argument("--route-m", type=int, default=300)
    collect(parser.parse_args())
