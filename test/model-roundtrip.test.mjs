import assert from 'node:assert/strict';
import {generateMDL, generateMDX, model, parseMDL, parseMDX} from '../dist/es/war3-model.mjs';

const source = 'Version { FormatVersion 900, } Model "test" { BlendTime 150, }';

{
    const parsed = parseMDL(` \n // leading comment
        ${source}
        // multiple comments before a block
        // another line
        Unknown "name with {" { // fake closing brace }
            Label "}";
            Nested { Value 1, }
        }
        Helper "node" {
            ObjectId 0, // inline comment
            // before another property
            DontInherit { Translation, Rotation, Scaling, },
            Billboarded,
        }
        // trailing comment without a newline`);
    const flags = model.NodeFlags.DontInheritTranslation | model.NodeFlags.DontInheritRotation |
        model.NodeFlags.DontInheritScaling | model.NodeFlags.Billboarded;
    assert.equal(parsed.Nodes[0].Flags & flags, flags);
    assert.equal(parseMDL(generateMDL(parsed)).Nodes[0].Flags, parsed.Nodes[0].Flags);
    assert.deepEqual([...parseMDX(generateMDX(parsed)).Info.MinimumExtent], [0, 0, 0]);
}

{
    const parsed = parseMDL(source + `
        Light "light" { ObjectId 0, DontInherit { Rotation, Scaling }, CameraAnchored, }
        ParticleEmitter "particle" { ObjectId 1, BillboardedLockZ, Particle { Path "test.mdl", } }
        ParticleEmitterPopcorn "popcorn" {
            ObjectId 2,
            Rotation 1 { Linear, 0: { 0, 0, 0.6, 0.8 }, }
            static Color { 0.25, 0.5, 1 },
        }
        PivotPoints 3 { { 1, 0, 0 }, { 2, 0, 0 }, { 3, 0, 0 }, }`);
    assert.equal(parsed.Nodes[0].Flags, model.NodeType.Light | model.NodeFlags.CameraAnchored |
        model.NodeFlags.DontInheritRotation | model.NodeFlags.DontInheritScaling);
    assert.equal(parsed.Nodes[1], parsed.ParticleEmitters[0]);
    assert.equal(parsed.Nodes[1].Flags, model.NodeType.ParticleEmitter | model.NodeFlags.BillboardedLockZ);
    assert.deepEqual([...parsed.Nodes[1].PivotPoint], [2, 0, 0]);
    assert.deepEqual([...parsed.Nodes[2].Rotation.Values], [0, 0, Math.fround(0.6), Math.fround(0.8)]);
    assert.deepEqual([...parsed.Nodes[2].Color], [1, 0.5, 0.25]);
    const converted = parseMDL(generateMDL(parseMDX(generateMDX(parsed))));
    assert.deepEqual(converted.Nodes.map(node => node.Flags), parsed.Nodes.map(node => node.Flags));
    assert.deepEqual([...converted.Nodes[2].Rotation.Values], [...parsed.Nodes[2].Rotation.Values]);
    assert.deepEqual([...converted.Nodes[2].Color], [...parsed.Nodes[2].Color]);
}

{
    const parsed = parseMDL(source + `
        GlobalSequences 1 { Duration 1000, }
        EventObject "SNDxTest" {
            ObjectId 0,
            EventTrack 2 { GlobalSeqId 0, 200, 400, }
        }
        EventObject "SNDxLocal" { ObjectId 1, EventTrack 1 { 300, } }`);
    for (const candidate of [parsed, parseMDX(generateMDX(parsed)), parseMDL(generateMDL(parsed))]) {
        assert.equal(candidate.EventObjects[0].GlobalSeqId, 0);
        assert.deepEqual([...candidate.EventObjects[0].EventTrack], [200, 400]);
        assert.equal(candidate.EventObjects[1].GlobalSeqId ?? null, null);
        assert.deepEqual([...candidate.EventObjects[1].EventTrack], [300]);
    }
}

console.log('MDL syntax, generic nodes, and event sequence round trips passed.');
