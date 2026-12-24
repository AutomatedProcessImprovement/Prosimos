# Order Management in the old form

A copy of the Order Management example (`testing_scripts/assets/order_management/`) as it was before it moved to the
`objects` sections: references with `object_attribute`, `o2o`, `tag_along` and `link_events`, and message entries
with `qualifier`, `carry`, `o2o`, `append` and `aggregate`. Its processes have no case objects, since the process keys
`object_type`, `qualifier`, `qualifier_by_activity` and `ocel_attributes` are gone.

It exists only for the tests of those settings. The last test that stops using it deletes it.
