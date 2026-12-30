"""Host the five ASCENT model_api routes on one loopback port, serially.

Only the Flask plumbing is shared. Inputs are requests from the original
clients, not ObjectNav's detector JPEG, SAM batches, or frontier frame log.
"""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path

from sparx_agency.core.common.file_digest import sha256_of
from sparx_agency.core.mapping.detection.ascent_releases import DFINE, RELEASES
from sparx_agency.core.mapping.detection.ascent_vocabulary import (
    CAPTION, COCO, COCO_SCORE, GOALS, LABELS, OPEN_SCORE, STAIR_SCORE)
from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.reference import (
    BLIP_WEIGHTS, MODEL_WEIGHTS, WIRE, check_origins, checkout, revisions, source_context, verify_model_files, versions)


def identity(root, source, packages, device, ram_device, operator):
    weights = root / 'pretrained_weights'
    components = {name: dict(checkpoint_files={r.filename: r.sha256}, checkpoint_sha256=r.sha256,
                             checkpoint_source=r.receipt()) for name, r in RELEASES.items()}
    caption = CAPTION + ' stair .'
    prep = dict(caption=caption, mixed_fallback_caption=CAPTION, goal_names=GOALS, stair_threshold=STAIR_SCORE,
                closed_prompts=list(COCO), open_prompts=[*LABELS, 'stair'],
                closed={'resolution': [640, 640], 'server_gate_exclusive': 0.4},
                open_vocab=dict(captions=[caption], backbone='Swin-T OGC', box_threshold=0.35,
                                text_threshold=0.25, resize=False, operator_sha256=operator))
    config = dict(conf_thresh=OPEN_SCORE, open_vocab_backend='grounding_dino',
                  closed=dict(conf_thresh=COCO_SCORE, model_path=str(weights / DFINE.filename)),
                  open_vocab_config=dict(conf_thresh=OPEN_SCORE,
                                         model_path=str(weights / RELEASES['grounding_dino'].filename)))
    detector = dict(backend='ascent', components=components, preprocessing=prep, detector_config=config,
                    wire=WIRE, checkpoint_sha256=DFINE.sha256)
    masks = dict(backend='model_api.sam_out', checkpoint_sha256=MODEL_WEIGHTS['mobile_sam.pt'],
                 mobile_sam_revision=source['MobileSAM'], model_type='vit_t', multimask_output=False, wire=WIRE)
    return dict(source=source, packages=packages, frontier_route='/frontier_itc',
                detector=dict(model='D-FINE-X + GroundingDINO', device=device, metadata=detector),
                segmenter=dict(model='mobile_sam.pt', device=device, metadata=masks),
                blip2=dict(name='blip2_image_text_matching', model_type='pretrain', match_head='itc',
                           weights=BLIP_WEIGHTS, wire=WIRE, device=device),
                ram=dict(weights=MODEL_WEIGHTS['ram_plus_swin_large_14m.pth'], device=ram_device))


def build_models(root):
    """Use release constructors, including deployment, precision and preprocessing defaults."""
    source, packages = revisions(root), versions()
    verify_model_files(root)
    torch = import_module('torch')
    if not torch.cuda.is_available():
        raise RuntimeError('The released GroundingDINO and ASCENT policy require CUDA')
    # Only the diagnostic laptop profile lacks room for the independent RAM++ tagger.
    ram_device = 'cpu' if packages['profile'] == 'sm120' else 'cuda:0'
    with source_context(root):
        wire = import_module('model_api.server_wrapper_out')
        api = {key: import_module('model_api.' + key + '_out') for key in
               ('dfine', 'grounding_dino', 'sam', 'ram', 'blip2itm')}
        operator = import_module('groundingdino._C')
        check_origins(root, [wire.__name__, 'src.core', 'groundingdino', 'third_party.MobileSAM.mobile_sam',
                             'mobile_sam.modeling', 'third_party.vlfm.vlfm.vlm.detections', 'ram',
                             *(mod.__name__ for mod in api.values())])
        if packages['profile'] == 'release':
            check_origins(root / 'third_party' / 'GroundingDINO', ['groundingdino._C'])
        info = identity(root, source, packages, 'cuda:0', ram_device, sha256_of(Path(operator.__file__ or '')))
        blip = api['blip2itm'].BLIP2ITM()
        dfine = api['dfine'].DFine('third_party/D-FINE/' + DFINE.config,
                                   'pretrained_weights/' + DFINE.filename, device='cuda')
        grounding = api['grounding_dino'].GroundingDINO()
        sam = api['sam'].MobileSAM('pretrained_weights/mobile_sam.pt')
        ram = api['ram'].RAM(device=torch.device(ram_device))
    return info, wire, dfine, grounding, sam, ram, blip


def _audit_inputs(app, models):
    """Hash inputs inside the server; do not reproduce the transforms in the recorder."""
    from flask import g
    from sparx_agency.tasks.planning.objnav_benchmark_runtime.mp3d.ascent_native.evidence import array_id

    _, _, dfine, grounding, sam, _, blip = models

    def observe(module, args):
        value = args[0]
        if isinstance(value, dict):
            value = value['image']
        g.tensor = array_id(value.detach().cpu().numpy())

    for model in (dfine.model, grounding.model, sam.predictor.model.image_encoder, blip.model):
        model.register_forward_pre_hook(observe)

    @app.after_request
    def record(response):
        if hasattr(g, 'decoded'):
            response.headers['X-Ascent-Inputs'] = json.dumps(
                dict(decoded=array_id(g.decoded), tensor=getattr(g, 'tensor', None)))
        return response


def create_app(models, *, audit_inputs=False):
    """The process_payload schemas from model_api/*_out.py at 8f7bbf90."""
    flask = import_module('flask')
    app = flask.Flask(__name__)
    info, wire, dfine, grounding, sam, ram, blip = models
    if audit_inputs:
        _audit_inputs(app, models)

    def image(payload):
        decoded = wire.str_to_image(payload['image'])
        if audit_inputs:
            flask.g.decoded = decoded
        return decoded

    @app.get('/health')
    def health():
        return flask.jsonify(info)

    @app.post('/dfine')
    def detect():
        return flask.jsonify(dfine.predict(image(flask.request.json)).to_json())

    @app.post('/gdino')
    def ground():
        data = flask.request.json
        return flask.jsonify(grounding.predict(image(data), caption=data['caption']).to_json())

    @app.post('/mobile_sam')
    def segment():
        data = flask.request.json
        mask = sam.segment_bbox(image(data), data['bbox'])
        return flask.jsonify(cropped_mask=wire.bool_arr_to_str(mask))

    @app.post('/ram')
    def tags():
        return flask.jsonify(ram.predict(image(flask.request.json)))

    @app.post('/frontier_itc')
    @app.post('/blip2itm')
    def similarity():
        data = flask.request.json
        if data['method'] != 'cosine':
            raise ValueError('The target pipeline only uses BLIP-2 ITC')
        return flask.jsonify(response=blip.cosine(image(data), data['txt']))

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18093)
    parser.add_argument('--audit-inputs', action='store_true', help='Return actual image and tensor digests in a header')
    args = parser.parse_args()
    app = create_app(build_models(checkout()), audit_inputs=args.audit_inputs)
    # SamPredictor has mutable per-image state. Never interleave set_image/predict.
    app.run(host='127.0.0.1', port=args.port, threaded=False, use_reloader=False)


if __name__ == '__main__':
    main()
