#include "artifact/layouts.h"

#include "artifact/formats.h"
#include "artifact/schema.h"

namespace infernix::artifact {

WeightGeometry describe_tensor(const TensorObject& object) {
    try {
        const QType gate_up = parse_format(object.format);
        const QType down    = object.down_format ? parse_format(*object.down_format) : gate_up;
        auto geometry = weight_geometry(gate_up, down, parse_layout(object.layout), object.shape);
        if (geometry.bytes != object.bytes || object.offset % geometry.alignment) {
            throw ArtifactError("encoded size or object alignment differs from layout");
        }
        return geometry;
    } catch (const std::exception& error) { throw ArtifactError(object.id + ": " + error.what()); }
}

} // namespace infernix::artifact
