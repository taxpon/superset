# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from collections.abc import Iterator

import pytest
from sqlalchemy import event
from sqlalchemy.orm.session import Session


@pytest.fixture
def statement_counter(session: Session) -> Iterator[list[str]]:
    """
    Count the statements issued against the in-memory metadata database.
    """
    statements: list[str] = []
    engine = session.get_bind()

    def before_cursor_execute(  # pylint: disable=too-many-arguments
        conn, cursor, statement, parameters, context, executemany
    ):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", before_cursor_execute)
    yield statements
    event.remove(engine, "before_cursor_execute", before_cursor_execute)


def test_create_custom_tagged_objects_query_count_is_constant(
    session: Session, statement_counter: list[str]
) -> None:
    """
    ``create_custom_tagged_objects`` must not issue queries per tag.
    """
    from superset.daos.tag import TagDAO
    from superset.tags.models import ObjectType, Tag, TaggedObject, TagType

    Tag.metadata.create_all(session.get_bind())  # pylint: disable=no-member

    def count_for(object_id: int, tag_names: list[str]) -> int:
        session.add_all(
            Tag(name=name, type=TagType.custom)
            for name in tag_names
            if not session.query(Tag).filter(Tag.name == name).first()
        )
        session.commit()

        statement_counter.clear()
        TagDAO.create_custom_tagged_objects(
            object_type=ObjectType.dashboard,
            object_id=object_id,
            tag_names=tag_names,
        )
        count = len(statement_counter)
        session.commit()
        return count

    two_tags = count_for(1, ["tag 1", "tag 2"])
    ten_tags = count_for(2, [f"tag {i}" for i in range(10)])

    assert two_tags == ten_tags

    # the associations were created, once each
    assert session.query(TaggedObject).filter_by(object_id=1).count() == 2
    assert session.query(TaggedObject).filter_by(object_id=2).count() == 10

    # and re-tagging with an overlapping set doesn't duplicate them
    count_for(1, ["tag 1", "tag 2", "tag 3"])
    assert session.query(TaggedObject).filter_by(object_id=1).count() == 3


def test_create_custom_tagged_objects_creates_missing_tags(session: Session) -> None:
    from superset.daos.tag import TagDAO
    from superset.tags.models import ObjectType, Tag, TaggedObject, TagType

    Tag.metadata.create_all(session.get_bind())  # pylint: disable=no-member

    TagDAO.create_custom_tagged_objects(
        object_type=ObjectType.dashboard,
        object_id=1,
        # duplicates and surrounding whitespace are collapsed
        tag_names=[" example tag ", "example tag", "other tag"],
    )
    session.commit()

    assert {tag.name for tag in session.query(Tag).all()} == {
        "example tag",
        "other tag",
    }
    assert {tag.type for tag in session.query(Tag).all()} == {TagType.custom}
    assert session.query(TaggedObject).filter_by(object_id=1).count() == 2


def test_user_favorite_tag(mocker):
    from superset.daos.tag import TagDAO

    # Mock the behavior of TagDAO and g
    mock_TagDAO = mocker.patch(  # noqa: N806
        "superset.daos.tag.TagDAO"
    )  # Replace with the actual path to TagDAO
    mock_TagDAO.find_by_id.return_value = mocker.MagicMock(users_favorited=[])

    mock_g = mocker.patch("superset.daos.tag.g")  # Replace with the actual path to g
    mock_g.user = mocker.MagicMock()

    # Call the function with a test tag_id
    TagDAO.favorite_tag_by_id_for_current_user(123)

    # Check that find_by_id was called with the right argument
    mock_TagDAO.find_by_id.assert_called_once_with(123)

    # Check that users_favorited was updated correctly
    assert mock_TagDAO.find_by_id().users_favorited == [mock_g.user]


def test_remove_user_favorite_tag(mocker):
    from superset.daos.tag import TagDAO

    # Mock the behavior of TagDAO and g
    mock_TagDAO = mocker.patch("superset.daos.tag.TagDAO")  # noqa: N806
    mock_tag = mocker.MagicMock(users_favorited=[])
    mock_TagDAO.find_by_id.return_value = mock_tag

    mock_g = mocker.patch("superset.daos.tag.g")  # Replace with the actual path to g
    mock_user = mocker.MagicMock()
    mock_g.user = mock_user

    # Append the mock user to the tag's list of favorited users
    mock_tag.users_favorited.append(mock_user)

    # Call the function with a test tag_id
    TagDAO.remove_user_favorite_tag(123)

    # Check that find_by_id was called with the right argument
    mock_TagDAO.find_by_id.assert_called_once_with(123)

    # Check that users_favorited no longer contains the user
    assert mock_user not in mock_tag.users_favorited


def test_remove_user_favorite_tag_no_user(mocker):
    from superset.daos.tag import TagDAO
    from superset.exceptions import MissingUserContextException

    # Mock the behavior of TagDAO and g
    mocker.patch("superset.daos.tag.db.session")  # noqa: F841
    mock_TagDAO = mocker.patch("superset.daos.tag.TagDAO")  # noqa: N806
    mock_tag = mocker.MagicMock(users_favorited=[])
    mock_TagDAO.find_by_id.return_value = mock_tag

    mock_g = mocker.patch("superset.daos.tag.g")  # Replace with the actual path to g

    # Test with no user
    mock_g.user = None
    with pytest.raises(MissingUserContextException):
        TagDAO.remove_user_favorite_tag(1)


def test_remove_user_favorite_tag_exc_raise(mocker):
    from superset.daos.tag import TagDAO

    # Mock the behavior of TagDAO and g
    mock_session = mocker.patch("superset.daos.tag.db.session")
    mock_TagDAO = mocker.patch("superset.daos.tag.TagDAO")  # noqa: N806
    mock_tag = mocker.MagicMock(users_favorited=[])
    mock_TagDAO.find_by_id.return_value = mock_tag

    mocker.patch(  # noqa: F841
        "superset.daos.tag.g"
    )  # Replace with the actual path to g  # noqa: F841

    # Test that exception is raised when commit fails
    mock_session.commit.side_effect = Exception("DB Error")
    with pytest.raises(Exception):  # noqa: B017, PT011
        TagDAO.remove_user_favorite_tag(1)


def test_user_favorite_tag_no_user(mocker):
    from superset.daos.tag import TagDAO
    from superset.exceptions import MissingUserContextException

    # Mock the behavior of TagDAO and g
    mocker.patch("superset.daos.tag.db.session")  # noqa: F841
    mock_TagDAO = mocker.patch("superset.daos.tag.TagDAO")  # noqa: N806
    mock_tag = mocker.MagicMock(users_favorited=[])
    mock_TagDAO.find_by_id.return_value = mock_tag

    mock_g = mocker.patch("superset.daos.tag.g")  # Replace with the actual path to g

    # Test with no user
    mock_g.user = None
    with pytest.raises(MissingUserContextException):
        TagDAO.favorite_tag_by_id_for_current_user(1)


def test_user_favorite_tag_exc_raise(mocker):
    from superset.daos.tag import TagDAO

    # Mock the behavior of TagDAO and g
    mock_session = mocker.patch("superset.daos.tag.db.session")
    mock_TagDAO = mocker.patch("superset.daos.tag.TagDAO")  # noqa: N806
    mock_tag = mocker.MagicMock(users_favorited=[])
    mock_TagDAO.find_by_id.return_value = mock_tag

    mocker.patch(  # noqa: F841
        "superset.daos.tag.g"
    )  # Replace with the actual path to g  # noqa: F841

    # Test that exception is raised when commit fails
    mock_session.commit.side_effect = Exception("DB Error")
    with pytest.raises(Exception):  # noqa: B017, PT011
        TagDAO.remove_user_favorite_tag(1)


def test_create_tag_relationship(mocker):
    from superset.daos.tag import TagDAO
    from superset.tags.models import (  # Assuming these are defined in the same module
        ObjectType,
    )

    mock_session = mocker.patch("superset.daos.tag.db.session")

    # Define a list of objects to tag
    objects_to_tag = [
        (ObjectType.query, 1),
        (ObjectType.chart, 2),
        (ObjectType.dashboard, 3),
    ]

    # Call the function
    tag = TagDAO.get_by_name("test_tag")
    TagDAO.create_tag_relationship(objects_to_tag, tag)

    # Verify that the correct number of TaggedObjects are added to the session
    assert mock_session.add_all.call_count == 1
    assert len(mock_session.add_all.call_args[0][0]) == len(objects_to_tag)
