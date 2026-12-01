'use strict';

import {parse as parseMDL} from '../../mdl/parse';
import {parse as parseMDX} from '../../mdx/parse';
import {generate as generateMDL} from '../../mdl/generate';
import {generate as generateMDX} from '../../mdx/generate';
import {AnimKeyframe, AnimVector, Camera, Layer, LineType, Model, Node, TVertexAnim} from '../../model';
import '../common/shim';

document.addEventListener('DOMContentLoaded', function init () {
    const container = document.querySelector('.container');
    const saveMDL = document.querySelector('.save[data-type="mdl"]');
    const saveMDX = document.querySelector('.save[data-type="mdx"]');
    const label = document.querySelector('.label');
    const log = document.querySelector('.log');
    let dropTarget;
    let model: Model;
    let cleanedName: string;
    let activeReader: FileReader;

    container.addEventListener('dragenter', function onDragEnter (event) {
        dropTarget = event.target;
        container.classList.add('container_drag');
        event.preventDefault();
    });
    container.addEventListener('dragleave', function onDragLeave (event) {
        if (event.target === dropTarget) {
            container.classList.remove('container_drag');
        }
    });
    container.addEventListener('dragover', function onDragLeave (event: DragEvent) {
        event.preventDefault();
        event.dataTransfer.dropEffect = 'copy';
    });
    container.addEventListener('drop', function onDrop (event: DragEvent) {
        event.preventDefault();
        container.classList.remove('container_drag');

        const file = event.dataTransfer.files && event.dataTransfer.files[0];
        if (!file) {
            return;
        }

        const reader = activeReader = new FileReader();
        const isMDX = /\.mdx$/i.test(file.name);
        container.classList.remove('container_with-data');

        reader.onload = () => {
            if (reader !== activeReader) return;
            try {
                if (isMDX) {
                    model = parseMDX(reader.result as ArrayBuffer);
                } else {
                    model = parseMDL(reader.result as string);
                }
            } catch (err) {
                showError(err);
                return;
            }

            cleanedName = file.name.replace(/\.[^.]+$/, '');
            processModel();
        };
        reader.onerror = () => {
            if (reader === activeReader) showError(reader.error);
        };

        if (isMDX) {
            reader.readAsArrayBuffer(file);
        } else {
            reader.readAsText(file);
        }
    });

    [saveMDL, saveMDX].forEach(button => {
        button.addEventListener('click', function save (event) {
            event.preventDefault();

            let res: Blob;
            const isMDL = button.getAttribute('data-type') === 'mdl';

            if (isMDL) {
                res = new Blob([generateMDL(model)], {type: 'octet/stream'});
            } else {
                res = new Blob([generateMDX(model)], {type: 'octet/stream'});
            }

            const link = document.createElement('a');
            link.style.display = 'none';
            document.body.appendChild(link);

            link.href = URL.createObjectURL(res);
            link.download = cleanedName + (isMDL ? '.mdl' : '.mdx');
            link.click();
            URL.revokeObjectURL(link.href);
            document.body.removeChild(link);
        });
    });

    function clearLog () {
        log.innerHTML = '';
    }

    function logStr (str) {
        const p = document.createElement('p');

        p.textContent = str;
        log.appendChild(p);
    }

    function processModel () {
        clearLog();
        logStr('Optimization is lossy, make sure to test result models');
        let totalKeys = 0,
            cleanedKeys = 0;

        const isSameKey = (keyframe0: AnimKeyframe, keyframe1: AnimKeyframe): boolean => {
            for (let i = 0; i < keyframe0.Vector.length; ++i) {
                if (keyframe0.Vector[i] !== keyframe1.Vector[i]) {
                    return false;
                }
            }
            return true;
        };

        const processKeys = (obj: Node | Camera | TVertexAnim | Layer, key: string): void => {
            const animVector: AnimVector = obj[key];
            const sequences = model.Sequences;
            const globalSequences = model.GlobalSequences;

            if (!animVector || !animVector.Keys) {
                return;
            }
            totalKeys += animVector.Keys.length;

            // Equal cubic keys can still define a curve via their tangents.
            if (animVector.LineType !== LineType.DontInterp && animVector.LineType !== LineType.Linear) return;
            const examined = new Set<AnimKeyframe>();
            const retained = new Set<AnimKeyframe>();

            const processAnim = (from: number, to: number): void => {
                const keys = [];

                for (const keyframe of animVector.Keys) {
                    if (keyframe.Frame >= from && keyframe.Frame <= to) {
                        keys.push(keyframe);
                        examined.add(keyframe);
                    }
                }
                for (let i = 0; i < keys.length; ++i) {
                    if (i === 0 || !isSameKey(keys[i], keys[i - 1]) ||
                        (i + 1 < keys.length && !isSameKey(keys[i], keys[i + 1]))) {
                        retained.add(keys[i]);
                    }
                }
            };

            if (animVector.GlobalSeqId != null) {
                processAnim(0, globalSequences[animVector.GlobalSeqId]);
            } else {
                for (const anim of sequences) {
                    processAnim(anim.Interval[0], anim.Interval[1]);
                }
            }

            const newKeys = animVector.Keys.filter(key => !examined.has(key) || retained.has(key));
            cleanedKeys += animVector.Keys.length - newKeys.length;

            animVector.Keys = newKeys;
        };

        model.Nodes.forEach(node => {
            processKeys(node, 'Translation');
            processKeys(node, 'Rotation');
            processKeys(node, 'Scaling');
            processKeys(node, 'Visibility');
            processKeys(node, 'EmissionRate');
            processKeys(node, 'Gravity');
            processKeys(node, 'Latitude');
            processKeys(node, 'LifeSpan');
            processKeys(node, 'InitVelocity');
            processKeys(node, 'Speed');
            processKeys(node, 'Variation');
            processKeys(node, 'Width');
            processKeys(node, 'Length');
            processKeys(node, 'AttenuationStart');
            processKeys(node, 'AttenuationEnd');
            processKeys(node, 'Color');
            processKeys(node, 'Intensity');
            processKeys(node, 'AmbIntensity');
            processKeys(node, 'AmbColor');
            processKeys(node, 'HeightAbove');
            processKeys(node, 'HeightBelow');
            processKeys(node, 'Alpha');
            processKeys(node, 'TextureSlot');
        });

        for (const camera of model.Cameras) {
            processKeys(camera, 'TargetTranslation');
            processKeys(camera, 'Translation');
            processKeys(camera, 'Rotation');
        }

        for (const anim of model.TextureAnims) {
            processKeys(anim, 'Translation');
            processKeys(anim, 'Rotation');
            processKeys(anim, 'Scaling');
        }

        for (const material of model.Materials) {
            for (const layer of material.Layers) {
                processKeys(layer, 'TextureID');
                processKeys(layer, 'Alpha');
            }
        }

        logStr(cleanedKeys + '/' + totalKeys + ' frames removed');

        container.classList.add('container_with-data');
    }

    function showError (err): void {
        container.classList.remove('container_with-data');
        label.textContent = err;
    }
});
